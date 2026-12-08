import CoreGraphics
import CoreVideo
import Foundation
import Metal
import MetalFX
import QuartzCore
import simd
import os

struct TelemetrySnapshot: Sendable {
    var inputFPS: Double = 0
    var outputFPS: Double = 0
    var gpuTimeMs: Double = 0
    var pipelineLatencyMs: Double = 0
    var pauseReason: FrameGenPauseReason = .none
    var isMetalFXActive: Bool = false
    var frameTimesMs: [Double] = []

    var isStaticScenePaused: Bool {
        pauseReason != .none
    }
}

private struct AspectUniforms {
    var scale: SIMD2<Float>
    var offset: SIMD2<Float>
}

private struct ColorGradingUniforms {
    var colorMatrix: simd_float3x3
    var offset: SIMD3<Float>
    var isLimitedRGB: Float
    var contrast: Float
    var vibrance: Float
    var brightnessBoost: Float
}

private struct PostProcessUniforms {
    var crtEnabled: Float
    var scanlineIntensity: Float
    var apertureGrille: Float
    var curvature: Float
    var sharpening: Float
    var debandingEnabled: Float
    var xdrHighlightBoost: Float
    var edrEnabled: Float
    var resolution: SIMD2<Float>
}

/// Multi-pass zero-latency Metal renderer:
/// 1. Zero-copy `CVMetalTextureCache` ingest + RGB Limited/Full & color grading
/// 2. Optional GPU optical-flow motion-compensated frame generation (2x FPS + HUD/Cutscene protection)
/// 3. Optional `MTLFXSpatialScaler` edge-aware Retina upscaling
/// 4. Final presentation with CAS sharpening, 8-bit de-banding, perceptual XDR highlight boost,
///    optional Retro CRT shader, and notch-aware aspect modes (`16:9 Fit`, `Fill Below Notch`, `Full Fill`).
final class MetalVideoRenderer: @unchecked Sendable {
    let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let textureCache: CVMetalTextureCache

    private let ingestBGRAPipeline: MTLRenderPipelineState
    private let ingestYCbCrPipeline: MTLRenderPipelineState
    private let presentPipelineSDR: MTLRenderPipelineState
    private let presentPipelineEDR: MTLRenderPipelineState

    private let frameGenerator: FrameGenerator?

    private var spatialScaler: MTLFXSpatialScaler?
    private var upscaledTexture: MTLTexture?
    private var scalerKey: (Int, Int, Int, Int, MTLPixelFormat) = (0, 0, 0, 0, .invalid)

    private var latestSourceTexture: MTLTexture?

    private struct LayerBox: @unchecked Sendable {
        weak var layer: CAMetalLayer?
        var topNotchFraction: Float = 0
    }

    private let layerLock = OSAllocatedUnfairLock<LayerBox>(initialState: LayerBox())
    private let settingsLock = OSAllocatedUnfairLock<RenderSettings>(initialState: RenderSettings())

    private struct TelemetryState {
        var inputFrameCount: Int = 0
        var outputFrameCount: Int = 0
        var lastReportTime: CFAbsoluteTime = CFAbsoluteTimeGetCurrent()
        var lastInputTime: CFAbsoluteTime = CFAbsoluteTimeGetCurrent()
        var recentFrameTimesMs: [Double] = []
        var latestGPUTimeMs: Double = 0
        var latestLatencyMs: Double = 0
        var pauseReason: FrameGenPauseReason = .none
        var isMetalFXActive: Bool = false
    }
    private let telemetryLock = OSAllocatedUnfairLock<TelemetryState>(initialState: TelemetryState())

    var onTelemetryUpdate: (@Sendable (TelemetrySnapshot) -> Void)?

    private static let bt709VideoMatrix = simd_float3x3(
        SIMD3<Float>(1.1643835,  1.1643835, 1.1643835),
        SIMD3<Float>(0.0,       -0.2132486, 2.1124018),
        SIMD3<Float>(1.7927411, -0.5329093, 0.0)
    )
    private static let bt709FullMatrix = simd_float3x3(
        SIMD3<Float>(1.0,  1.0,       1.0),
        SIMD3<Float>(0.0, -0.1873243, 1.8556),
        SIMD3<Float>(1.5748, -0.4681243, 0.0)
    )
    private static let bt601VideoMatrix = simd_float3x3(
        SIMD3<Float>(1.1643835,  1.1643835, 1.1643835),
        SIMD3<Float>(0.0,       -0.3917623, 2.0172321),
        SIMD3<Float>(1.5960268, -0.8129676, 0.0)
    )
    private static let bt601FullMatrix = simd_float3x3(
        SIMD3<Float>(1.0,  1.0,       1.0),
        SIMD3<Float>(0.0, -0.3441363, 1.772),
        SIMD3<Float>(1.402, -0.7141363, 0.0)
    )
    private static let identityMatrix = matrix_identity_float3x3

    static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct VertexOut {
        float4 position [[position]];
        float2 texCoord;
    };

    struct AspectUniforms {
        float2 scale;
        float2 offset;
    };

    struct ColorGradingUniforms {
        float3x3 colorMatrix;
        float3 offset;
        float isLimitedRGB;
        float contrast;
        float vibrance;
        float brightnessBoost;
    };

    struct PostProcessUniforms {
        float crtEnabled;
        float scanlineIntensity;
        float apertureGrille;
        float curvature;
        float sharpening;
        float debandingEnabled;
        float xdrHighlightBoost;
        float edrEnabled;
        float2 resolution;
    };

    vertex VertexOut vertexFullQuad(uint vertexID [[vertex_id]]) {
        constexpr float2 positions[4] = {
            float2(-1.0, -1.0),
            float2( 1.0, -1.0),
            float2(-1.0,  1.0),
            float2( 1.0,  1.0)
        };
        constexpr float2 texCoords[4] = {
            float2(0.0, 1.0),
            float2(1.0, 1.0),
            float2(0.0, 0.0),
            float2(1.0, 0.0)
        };
        VertexOut out;
        out.position = float4(positions[vertexID], 0.0, 1.0);
        out.texCoord = texCoords[vertexID];
        return out;
    }

    vertex VertexOut vertexAspectFit(
        uint vertexID [[vertex_id]],
        constant AspectUniforms &aspect [[buffer(0)]]
    ) {
        constexpr float2 positions[4] = {
            float2(-1.0, -1.0),
            float2( 1.0, -1.0),
            float2(-1.0,  1.0),
            float2( 1.0,  1.0)
        };
        constexpr float2 texCoords[4] = {
            float2(0.0, 1.0),
            float2(1.0, 1.0),
            float2(0.0, 0.0),
            float2(1.0, 0.0)
        };
        VertexOut out;
        out.position = float4(positions[vertexID] * aspect.scale + aspect.offset, 0.0, 1.0);
        out.texCoord = texCoords[vertexID];
        return out;
    }

    inline float3 applyColorGrading(float3 rgb, constant ColorGradingUniforms &u) {
        if (u.isLimitedRGB > 0.5) {
            rgb = (rgb - (16.0 / 255.0)) * (255.0 / 219.0);
        }
        rgb = saturate(rgb);
        rgb = (rgb - 0.5) * u.contrast + 0.5;

        float luma = dot(rgb, float3(0.2126, 0.7152, 0.0722));
        float maxC = max(rgb.r, max(rgb.g, rgb.b));
        float minC = min(rgb.r, min(rgb.g, rgb.b));
        float sat = maxC - minC;
        float vibAmount = u.vibrance * (1.0 - sat);
        rgb = mix(float3(luma), rgb, 1.0 + vibAmount);

        rgb = max(rgb, float3(0.0)) * u.brightnessBoost;
        return saturate(rgb);
    }

    fragment float4 fragmentIngestBGRA(
        VertexOut in [[stage_in]],
        texture2d<float, access::sample> colorTexture [[texture(0)]],
        constant ColorGradingUniforms &u [[buffer(0)]]
    ) {
        constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
        float3 rgb = colorTexture.sample(s, in.texCoord).rgb;
        return float4(applyColorGrading(rgb, u), 1.0);
    }

    fragment float4 fragmentIngestYCbCr(
        VertexOut in [[stage_in]],
        texture2d<float, access::sample> yTexture [[texture(0)]],
        texture2d<float, access::sample> cbcrTexture [[texture(1)]],
        constant ColorGradingUniforms &u [[buffer(0)]]
    ) {
        constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
        float y = yTexture.sample(s, in.texCoord).r;
        float2 cbcr = cbcrTexture.sample(s, in.texCoord).rg;
        float3 ycbcr = float3(y, cbcr.x, cbcr.y) + u.offset;
        float3 rgb = u.colorMatrix * ycbcr;
        return float4(applyColorGrading(rgb, u), 1.0);
    }

    // Fast hash for subtle triangular dither during 8-bit de-banding
    inline float hash12(float2 p) {
        float3 p3 = fract(float3(p.xyx) * 0.1031);
        p3 += dot(p3, p3.yzx + 33.33);
        return fract((p3.x + p3.y) * p3.z);
    }

    fragment float4 fragmentPresent(
        VertexOut in [[stage_in]],
        texture2d<float, access::sample> sourceTexture [[texture(0)]],
        constant PostProcessUniforms &u [[buffer(0)]]
    ) {
        constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
        float2 uv = in.texCoord;
        float2 texel = 1.0 / max(u.resolution, float2(1.0));

        // Optional CRT barrel curvature before sampling
        float2 centered = uv * 2.0 - 1.0;
        if (u.crtEnabled > 0.5) {
            float2 offset = centered.yx / (4.5 - u.curvature * 10.0);
            centered += centered * offset * offset * u.curvature * 6.0;
            uv = centered * 0.5 + 0.5;
            if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
                return float4(0.0, 0.0, 0.0, 1.0);
            }
        }

        float3 center = sourceTexture.sample(s, uv).rgb;
        float3 rgb = center;

        // 1. 8-bit Gradient De-Banding (smooths sky / night-time UVC capture banding)
        if (u.debandingEnabled > 0.5) {
            float2 r = texel * 6.0;
            float3 d1 = sourceTexture.sample(s, clamp(uv + float2( r.x,  r.y), 0.0, 1.0)).rgb;
            float3 d2 = sourceTexture.sample(s, clamp(uv + float2(-r.x,  r.y), 0.0, 1.0)).rgb;
            float3 d3 = sourceTexture.sample(s, clamp(uv + float2( r.x, -r.y), 0.0, 1.0)).rgb;
            float3 d4 = sourceTexture.sample(s, clamp(uv + float2(-r.x, -r.y), 0.0, 1.0)).rgb;
            float3 avg = 0.25 * (d1 + d2 + d3 + d4);
            float3 diff = abs(rgb - avg);
            float maxDiff = max(diff.r, max(diff.g, diff.b));
            // Only smooth flat/gradual regions (< 14/255), leaving sharp edges untouched
            float blend = 1.0 - smoothstep(0.015, 0.055, maxDiff);
            float dither = (hash12(in.position.xy) - 0.5) / 255.0;
            rgb = mix(rgb, avg + dither, blend * 0.75);
        }

        // 2. Contrast-Adaptive Sharpening (CAS / RCAS-style 5-tap with zero ringing)
        if (u.sharpening > 0.005) {
            float3 n = sourceTexture.sample(s, clamp(uv + float2(0.0, -texel.y), 0.0, 1.0)).rgb;
            float3 south = sourceTexture.sample(s, clamp(uv + float2(0.0,  texel.y), 0.0, 1.0)).rgb;
            float3 w = sourceTexture.sample(s, clamp(uv + float2(-texel.x, 0.0), 0.0, 1.0)).rgb;
            float3 e = sourceTexture.sample(s, clamp(uv + float2( texel.x, 0.0), 0.0, 1.0)).rgb;

            float3 minRGB = min(rgb, min(min(n, south), min(w, e)));
            float3 maxRGB = max(rgb, max(max(n, south), max(w, e)));

            // Local contrast-adaptive weight avoids over-sharpening already high-contrast edges
            float3 contrast = maxRGB - minRGB;
            float3 amp = saturate(min(minRGB, 1.0 - maxRGB) / max(maxRGB, float3(1e-4)));
            amp = sqrt(amp);
            float3 weight = -(u.sharpening * 0.22) * amp * (1.0 - contrast * 0.4);

            float3 sharp = (rgb + (n + south + w + e) * weight) / (1.0 + 4.0 * weight);
            rgb = clamp(sharp, minRGB, maxRGB);
        }

        // 3. Optional Retro CRT scanlines & aperture grille
        if (u.crtEnabled > 0.5) {
            float scanPhase = sin(uv.y * u.resolution.y * 3.14159265);
            float scanMask = mix(1.0, 0.65 + 0.35 * scanPhase * scanPhase, u.scanlineIntensity);

            float pixelX = uv.x * u.resolution.x;
            float3 grille = float3(
                0.85 + 0.15 * sin(pixelX * 2.0943951),
                0.85 + 0.15 * sin(pixelX * 2.0943951 + 2.0943951),
                0.85 + 0.15 * sin(pixelX * 2.0943951 + 4.1887902)
            );
            float3 grilleMask = mix(float3(1.0), grille, u.apertureGrille);
            float vig = saturate(1.0 - dot(centered * 0.45, centered * 0.45) * u.curvature * 4.0);
            rgb = rgb * scanMask * grilleMask * vig;
        }

        // 4. Perceptual SDR -> XDR Highlight Boost (Inverse Tone Mapping into EDR headroom > 1.0)
        if (u.edrEnabled > 0.5 && u.xdrHighlightBoost > 0.005) {
            float luma = dot(rgb, float3(0.2126, 0.7152, 0.0722));
            float highlight = smoothstep(0.60, 1.0, luma);
            rgb = max(rgb, float3(0.0)) * (1.0 + highlight * highlight * u.xdrHighlightBoost);
            return float4(rgb, 1.0);
        }

        return float4(saturate(rgb), 1.0);
    }
    """

    init?() {
        guard let device = MTLCreateSystemDefaultDevice(),
              let commandQueue = device.makeCommandQueue(),
              let library = try? device.makeLibrary(source: Self.shaderSource, options: nil) else {
            return nil
        }

        var cache: CVMetalTextureCache?
        guard CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache) == kCVReturnSuccess,
              let textureCache = cache else {
            return nil
        }

        guard let fullQuadVert = library.makeFunction(name: "vertexFullQuad"),
              let aspectVert = library.makeFunction(name: "vertexAspectFit"),
              let ingestBGRAFn = library.makeFunction(name: "fragmentIngestBGRA"),
              let ingestYCbCrFn = library.makeFunction(name: "fragmentIngestYCbCr"),
              let presentFn = library.makeFunction(name: "fragmentPresent") else {
            return nil
        }

        let bgraDesc = MTLRenderPipelineDescriptor()
        bgraDesc.vertexFunction = fullQuadVert
        bgraDesc.fragmentFunction = ingestBGRAFn
        bgraDesc.colorAttachments[0].pixelFormat = .bgra8Unorm

        let ycbcrDesc = MTLRenderPipelineDescriptor()
        ycbcrDesc.vertexFunction = fullQuadVert
        ycbcrDesc.fragmentFunction = ingestYCbCrFn
        ycbcrDesc.colorAttachments[0].pixelFormat = .bgra8Unorm

        let presentSDRDesc = MTLRenderPipelineDescriptor()
        presentSDRDesc.vertexFunction = aspectVert
        presentSDRDesc.fragmentFunction = presentFn
        presentSDRDesc.colorAttachments[0].pixelFormat = .bgra8Unorm

        let presentEDRDesc = MTLRenderPipelineDescriptor()
        presentEDRDesc.vertexFunction = aspectVert
        presentEDRDesc.fragmentFunction = presentFn
        presentEDRDesc.colorAttachments[0].pixelFormat = .rgba16Float

        do {
            self.ingestBGRAPipeline = try device.makeRenderPipelineState(descriptor: bgraDesc)
            self.ingestYCbCrPipeline = try device.makeRenderPipelineState(descriptor: ycbcrDesc)
            self.presentPipelineSDR = try device.makeRenderPipelineState(descriptor: presentSDRDesc)
            self.presentPipelineEDR = try device.makeRenderPipelineState(descriptor: presentEDRDesc)
        } catch {
            return nil
        }

        self.device = device
        self.commandQueue = commandQueue
        self.textureCache = textureCache
        self.frameGenerator = FrameGenerator(device: device)
    }

    func attach(layer: CAMetalLayer?) {
        let newBox = LayerBox(layer: layer)
        layerLock.withLock { box in
            box.layer = newBox.layer
        }
        let settings = settingsLock.withLock { $0 }
        applyLayerDisplaySettings(box: newBox, settings: settings)
    }

    func setTopNotchFraction(_ fraction: Float) {
        layerLock.withLock { box in
            box.topNotchFraction = max(0, min(0.25, fraction))
        }
    }

    func updateSettings(_ newSettings: RenderSettings) {
        let previous = settingsLock.withLock { current -> RenderSettings in
            let old = current
            current = newSettings
            return old
        }
        if previous.frameGenEnabled != newSettings.frameGenEnabled ||
           previous.frameGenBackend != newSettings.frameGenBackend {
            frameGenerator?.resetHistory()
        }
        let box = layerLock.withLock { $0 }
        applyLayerDisplaySettings(box: box, settings: newSettings)
    }

    private func applyLayerDisplaySettings(box: LayerBox, settings: RenderSettings) {
        DispatchQueue.main.async {
            guard let layer = box.layer else { return }
            let wantsEDR = settings.edrEnabled
            layer.wantsExtendedDynamicRangeContent = wantsEDR
            let desiredFormat: MTLPixelFormat = wantsEDR ? .rgba16Float : .bgra8Unorm
            if layer.pixelFormat != desiredFormat {
                layer.pixelFormat = desiredFormat
            }
            if wantsEDR {
                layer.colorspace = CGColorSpace(name: CGColorSpace.extendedSRGB)
            } else {
                layer.colorspace = CGColorSpace(name: CGColorSpace.sRGB)
            }
            layer.displaySyncEnabled = settings.frameGenEnabled || settings.targetRefreshRate != .auto
        }
    }

    func render(pixelBuffer: CVPixelBuffer) {
        let layerState = layerLock.withLock { $0 }
        guard let metalLayer = layerState.layer else { return }

        let drawableSize = metalLayer.drawableSize
        guard drawableSize.width >= 1, drawableSize.height >= 1 else { return }

        let settings = settingsLock.withLock { $0 }
        let frameStart = CFAbsoluteTimeGetCurrent()

        autoreleasepool {
            let width = CVPixelBufferGetWidth(pixelBuffer)
            let height = CVPixelBufferGetHeight(pixelBuffer)
            guard width > 0, height > 0 else { return }

            guard let currentTarget = frameGenerator?.prepareCurrentFrameTarget(
                width: width,
                height: height,
                pixelFormat: .bgra8Unorm
            ) else {
                return
            }

            guard let ingestCmd = commandQueue.makeCommandBuffer() else { return }

            guard encodeIngestPass(
                commandBuffer: ingestCmd,
                pixelBuffer: pixelBuffer,
                destination: currentTarget,
                settings: settings
            ) else {
                return
            }

            latestSourceTexture = currentTarget

            var synthesizedTex: MTLTexture?
            var pauseReason: FrameGenPauseReason = .none
            if settings.frameGenEnabled, let frameGenerator {
                let result = frameGenerator.encodeSynthesis(commandBuffer: ingestCmd, settings: settings)
                synthesizedTex = result.texture
                pauseReason = result.pauseReason
            }

            let drawableWidth = Int(drawableSize.width)
            let drawableHeight = Int(drawableSize.height)

            if let synthesizedTex {
                let (presentTexA, usedFXA) = encodeOptionalSpatialUpscale(
                    commandBuffer: ingestCmd,
                    source: synthesizedTex,
                    targetWidth: drawableWidth,
                    targetHeight: drawableHeight,
                    enabled: settings.metalFXUpscalingEnabled
                )
                encodePresentPass(
                    commandBuffer: ingestCmd,
                    metalLayer: metalLayer,
                    topNotchFraction: layerState.topNotchFraction,
                    source: presentTexA,
                    settings: settings,
                    minimumDuration: nil
                )
                attachGPUCompletionTiming(commandBuffer: ingestCmd, frameStart: frameStart)
                ingestCmd.commit()

                if let realCmd = commandQueue.makeCommandBuffer() {
                    let (presentTexB, _) = encodeOptionalSpatialUpscale(
                        commandBuffer: realCmd,
                        source: currentTarget,
                        targetWidth: drawableWidth,
                        targetHeight: drawableHeight,
                        enabled: settings.metalFXUpscalingEnabled
                    )
                    let minDuration = settings.targetRefreshRate.frameIntervalSeconds ?? (1.0 / 120.0)
                    encodePresentPass(
                        commandBuffer: realCmd,
                        metalLayer: metalLayer,
                        topNotchFraction: layerState.topNotchFraction,
                        source: presentTexB,
                        settings: settings,
                        minimumDuration: minDuration
                    )
                    realCmd.commit()
                }
                recordTelemetry(
                    frameStart: frameStart,
                    outputFramesProduced: 2,
                    pauseReason: .none,
                    isMetalFXActive: usedFXA
                )
            } else {
                let (presentTex, usedFX) = encodeOptionalSpatialUpscale(
                    commandBuffer: ingestCmd,
                    source: currentTarget,
                    targetWidth: drawableWidth,
                    targetHeight: drawableHeight,
                    enabled: settings.metalFXUpscalingEnabled
                )
                encodePresentPass(
                    commandBuffer: ingestCmd,
                    metalLayer: metalLayer,
                    topNotchFraction: layerState.topNotchFraction,
                    source: presentTex,
                    settings: settings,
                    minimumDuration: settings.targetRefreshRate.frameIntervalSeconds
                )
                attachGPUCompletionTiming(commandBuffer: ingestCmd, frameStart: frameStart)
                ingestCmd.commit()

                recordTelemetry(
                    frameStart: frameStart,
                    outputFramesProduced: 1,
                    pauseReason: pauseReason,
                    isMetalFXActive: usedFX
                )
            }
        }
    }

    func captureLatestCGImage() -> CGImage? {
        guard let sourceTex = latestSourceTexture else { return nil }
        let width = sourceTex.width
        let height = sourceTex.height
        guard width > 0, height > 0 else { return nil }

        let bytesPerRow = width * 4
        let stagingDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm,
            width: width,
            height: height,
            mipmapped: false
        )
        stagingDesc.storageMode = .shared
        stagingDesc.usage = [.shaderRead]

        guard let staging = device.makeTexture(descriptor: stagingDesc),
              let cmd = commandQueue.makeCommandBuffer(),
              let blit = cmd.makeBlitCommandEncoder() else {
            return nil
        }

        blit.copy(
            from: sourceTex,
            sourceSlice: 0,
            sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: width, height: height, depth: 1),
            to: staging,
            destinationSlice: 0,
            destinationLevel: 0,
            destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
        )
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        var data = Data(count: bytesPerRow * height)
        data.withUnsafeMutableBytes { raw in
            if let base = raw.baseAddress {
                staging.getBytes(
                    base,
                    bytesPerRow: bytesPerRow,
                    from: MTLRegionMake2D(0, 0, width, height),
                    mipmapLevel: 0
                )
            }
        }

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        return CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        )
    }

    func clear() {
        frameGenerator?.resetHistory()
        latestSourceTexture = nil

        guard let metalLayer = layerLock.withLock({ $0 }).layer else { return }
        let drawableSize = metalLayer.drawableSize
        guard drawableSize.width >= 1, drawableSize.height >= 1 else { return }

        autoreleasepool {
            guard let drawable = metalLayer.nextDrawable(),
                  let commandBuffer = commandQueue.makeCommandBuffer() else {
                return
            }
            let renderPass = MTLRenderPassDescriptor()
            renderPass.colorAttachments[0].texture = drawable.texture
            renderPass.colorAttachments[0].loadAction = .clear
            renderPass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
            renderPass.colorAttachments[0].storeAction = .store

            if let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPass) {
                encoder.endEncoding()
            }
            commandBuffer.present(drawable)
            commandBuffer.commit()
        }
    }

    // MARK: - Pipeline Passes

    private func encodeIngestPass(
        commandBuffer: MTLCommandBuffer,
        pixelBuffer: CVPixelBuffer,
        destination: MTLTexture,
        settings: RenderSettings
    ) -> Bool {
        let renderPass = MTLRenderPassDescriptor()
        renderPass.colorAttachments[0].texture = destination
        renderPass.colorAttachments[0].loadAction = .dontCare
        renderPass.colorAttachments[0].storeAction = .store

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPass) else {
            return false
        }

        let pixelFormat = CVPixelBufferGetPixelFormatType(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)

        var grading = ColorGradingUniforms(
            colorMatrix: Self.identityMatrix,
            offset: .zero,
            isLimitedRGB: settings.rgbRange == .limited ? 1.0 : 0.0,
            contrast: settings.contrast,
            vibrance: settings.vibrance,
            brightnessBoost: settings.brightnessBoost
        )

        switch pixelFormat {
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
             kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:
            guard let yTex = makeTexture(from: pixelBuffer, pixelFormat: .r8Unorm, planeIndex: 0),
                  let cbcrTex = makeTexture(from: pixelBuffer, pixelFormat: .rg8Unorm, planeIndex: 1) else {
                encoder.endEncoding()
                return false
            }
            let isFullRange = (pixelFormat == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
            let isHD = (height >= 720)
            switch (isHD, isFullRange) {
            case (true, false):
                grading.colorMatrix = Self.bt709VideoMatrix
                grading.offset = SIMD3<Float>(-16.0 / 255.0, -0.5, -0.5)
            case (true, true):
                grading.colorMatrix = Self.bt709FullMatrix
                grading.offset = SIMD3<Float>(0.0, -0.5, -0.5)
            case (false, false):
                grading.colorMatrix = Self.bt601VideoMatrix
                grading.offset = SIMD3<Float>(-16.0 / 255.0, -0.5, -0.5)
            case (false, true):
                grading.colorMatrix = Self.bt601FullMatrix
                grading.offset = SIMD3<Float>(0.0, -0.5, -0.5)
            }

            encoder.setRenderPipelineState(ingestYCbCrPipeline)
            encoder.setFragmentTexture(yTex, index: 0)
            encoder.setFragmentTexture(cbcrTex, index: 1)
            encoder.setFragmentBytes(&grading, length: MemoryLayout<ColorGradingUniforms>.stride, index: 0)
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)

        default:
            guard let bgraTex = makeTexture(from: pixelBuffer, pixelFormat: .bgra8Unorm, planeIndex: 0) else {
                encoder.endEncoding()
                return false
            }
            encoder.setRenderPipelineState(ingestBGRAPipeline)
            encoder.setFragmentTexture(bgraTex, index: 0)
            encoder.setFragmentBytes(&grading, length: MemoryLayout<ColorGradingUniforms>.stride, index: 0)
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        }

        encoder.endEncoding()
        return true
    }

    private func encodeOptionalSpatialUpscale(
        commandBuffer: MTLCommandBuffer,
        source: MTLTexture,
        targetWidth: Int,
        targetHeight: Int,
        enabled: Bool
    ) -> (MTLTexture, Bool) {
        guard enabled,
              MTLFXSpatialScalerDescriptor.supportsDevice(device) else {
            return (source, false)
        }

        let videoAspect = Double(source.width) / Double(source.height)
        let drawableAspect = Double(targetWidth) / Double(targetHeight)
        let fitW: Int
        let fitH: Int
        if videoAspect > drawableAspect {
            fitW = targetWidth
            fitH = max(1, Int((Double(targetWidth) / videoAspect).rounded()))
        } else {
            fitH = targetHeight
            fitW = max(1, Int((Double(targetHeight) * videoAspect).rounded()))
        }

        guard fitW > source.width || fitH > source.height else {
            return (source, false)
        }

        let key = (source.width, source.height, fitW, fitH, source.pixelFormat)
        if key != scalerKey || spatialScaler == nil || upscaledTexture == nil {
            let desc = MTLFXSpatialScalerDescriptor()
            desc.inputWidth = source.width
            desc.inputHeight = source.height
            desc.outputWidth = fitW
            desc.outputHeight = fitH
            desc.colorTextureFormat = source.pixelFormat
            desc.outputTextureFormat = source.pixelFormat
            desc.colorProcessingMode = .perceptual

            if let scaler = desc.makeSpatialScaler(device: device) {
                let outDesc = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: source.pixelFormat,
                    width: fitW,
                    height: fitH,
                    mipmapped: false
                )
                outDesc.usage = [.shaderRead, .shaderWrite, .renderTarget]
                outDesc.storageMode = .private
                if let outTex = device.makeTexture(descriptor: outDesc) {
                    self.spatialScaler = scaler
                    self.upscaledTexture = outTex
                    self.scalerKey = key
                }
            }
        }

        guard let scaler = spatialScaler, let outTex = upscaledTexture else {
            return (source, false)
        }

        scaler.colorTexture = source
        scaler.outputTexture = outTex
        scaler.encode(commandBuffer: commandBuffer)
        return (outTex, true)
    }

    private func encodePresentPass(
        commandBuffer: MTLCommandBuffer,
        metalLayer: CAMetalLayer,
        topNotchFraction: Float,
        source: MTLTexture,
        settings: RenderSettings,
        minimumDuration: CFTimeInterval?
    ) {
        guard let drawable = metalLayer.nextDrawable() else { return }

        var aspectUniforms = Self.aspectTransform(
            mode: settings.aspectMode,
            videoWidth: Float(source.width),
            videoHeight: Float(source.height),
            drawableWidth: Float(drawable.texture.width),
            drawableHeight: Float(drawable.texture.height),
            topNotchFraction: topNotchFraction
        )

        let isEDRDrawable = (drawable.texture.pixelFormat == .rgba16Float)
        var postUniforms = PostProcessUniforms(
            crtEnabled: settings.crtEnabled ? 1.0 : 0.0,
            scanlineIntensity: settings.scanlineIntensity,
            apertureGrille: settings.apertureGrille,
            curvature: settings.screenCurvature,
            sharpening: settings.sharpening,
            debandingEnabled: settings.debandingEnabled ? 1.0 : 0.0,
            xdrHighlightBoost: settings.xdrHighlightBoost,
            edrEnabled: (settings.edrEnabled && isEDRDrawable) ? 1.0 : 0.0,
            resolution: SIMD2<Float>(Float(source.width), Float(source.height))
        )

        let renderPass = MTLRenderPassDescriptor()
        renderPass.colorAttachments[0].texture = drawable.texture
        renderPass.colorAttachments[0].loadAction = .clear
        renderPass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        renderPass.colorAttachments[0].storeAction = .store

        if let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPass) {
            encoder.setRenderPipelineState(isEDRDrawable ? presentPipelineEDR : presentPipelineSDR)
            encoder.setVertexBytes(&aspectUniforms, length: MemoryLayout<AspectUniforms>.stride, index: 0)
            encoder.setFragmentTexture(source, index: 0)
            encoder.setFragmentBytes(&postUniforms, length: MemoryLayout<PostProcessUniforms>.stride, index: 0)
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
            encoder.endEncoding()
        }

        if let minimumDuration, minimumDuration > 0 {
            commandBuffer.present(drawable, afterMinimumDuration: minimumDuration)
        } else {
            commandBuffer.present(drawable)
        }
    }

    // MARK: - Helpers & Telemetry

    private func attachGPUCompletionTiming(commandBuffer: MTLCommandBuffer, frameStart: CFAbsoluteTime) {
        commandBuffer.addCompletedHandler { [weak self] buffer in
            guard let self else { return }
            let gpuMs = max(0, (buffer.gpuEndTime - buffer.gpuStartTime) * 1000.0)
            let latencyMs = max(0, (CFAbsoluteTimeGetCurrent() - frameStart) * 1000.0)
            self.telemetryLock.withLock { state in
                state.latestGPUTimeMs = gpuMs
                state.latestLatencyMs = latencyMs
            }
        }
    }

    private func recordTelemetry(
        frameStart: CFAbsoluteTime,
        outputFramesProduced: Int,
        pauseReason: FrameGenPauseReason,
        isMetalFXActive: Bool
    ) {
        let snapshot: TelemetrySnapshot? = telemetryLock.withLock { state in
            let frameDeltaMs = (frameStart - state.lastInputTime) * 1000.0
            state.lastInputTime = frameStart
            if frameDeltaMs > 0.1 && frameDeltaMs < 250 {
                state.recentFrameTimesMs.append(frameDeltaMs)
                if state.recentFrameTimesMs.count > 60 {
                    state.recentFrameTimesMs.removeFirst(state.recentFrameTimesMs.count - 60)
                }
            }

            state.inputFrameCount += 1
            state.outputFrameCount += outputFramesProduced
            state.pauseReason = pauseReason
            state.isMetalFXActive = isMetalFXActive

            let elapsed = frameStart - state.lastReportTime
            guard elapsed >= 0.5 else { return nil }

            let inputFPS = Double(state.inputFrameCount) / elapsed
            let outputFPS = Double(state.outputFrameCount) / elapsed
            state.inputFrameCount = 0
            state.outputFrameCount = 0
            state.lastReportTime = frameStart

            return TelemetrySnapshot(
                inputFPS: inputFPS,
                outputFPS: outputFPS,
                gpuTimeMs: state.latestGPUTimeMs,
                pipelineLatencyMs: state.latestLatencyMs,
                pauseReason: state.pauseReason,
                isMetalFXActive: state.isMetalFXActive,
                frameTimesMs: state.recentFrameTimesMs
            )
        }

        if let snapshot {
            onTelemetryUpdate?(snapshot)
        }
    }

    private func makeTexture(
        from pixelBuffer: CVPixelBuffer,
        pixelFormat: MTLPixelFormat,
        planeIndex: Int
    ) -> MTLTexture? {
        let width: Int
        let height: Int
        if CVPixelBufferIsPlanar(pixelBuffer) {
            width = CVPixelBufferGetWidthOfPlane(pixelBuffer, planeIndex)
            height = CVPixelBufferGetHeightOfPlane(pixelBuffer, planeIndex)
        } else {
            width = CVPixelBufferGetWidth(pixelBuffer)
            height = CVPixelBufferGetHeight(pixelBuffer)
        }

        var cvTexture: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            textureCache,
            pixelBuffer,
            nil,
            pixelFormat,
            width,
            height,
            planeIndex,
            &cvTexture
        )
        guard status == kCVReturnSuccess, let cvTexture else {
            return nil
        }
        return CVMetalTextureGetTexture(cvTexture)
    }

    private static func aspectTransform(
        mode: AspectMode,
        videoWidth: Float,
        videoHeight: Float,
        drawableWidth: Float,
        drawableHeight: Float,
        topNotchFraction: Float
    ) -> AspectUniforms {
        let videoAspect = videoWidth / max(1, videoHeight)
        let drawableAspect = drawableWidth / max(1, drawableHeight)

        switch mode {
        case .fit:
            if videoAspect > drawableAspect {
                return AspectUniforms(scale: SIMD2<Float>(1.0, drawableAspect / videoAspect), offset: .zero)
            } else {
                return AspectUniforms(scale: SIMD2<Float>(videoAspect / drawableAspect, 1.0), offset: .zero)
            }

        case .fullFill:
            if videoAspect > drawableAspect {
                return AspectUniforms(scale: SIMD2<Float>(videoAspect / drawableAspect, 1.0), offset: .zero)
            } else {
                return AspectUniforms(scale: SIMD2<Float>(1.0, drawableAspect / videoAspect), offset: .zero)
            }

        case .fillBelowNotch:
            let usableHeightFraction = max(0.5, 1.0 - topNotchFraction)
            let usableAspect = drawableWidth / max(1, drawableHeight * usableHeightFraction)
            let yOffset = -topNotchFraction // Shift quad downward in NDC (-1..1) so top edge sits below notch
            if videoAspect > usableAspect {
                return AspectUniforms(
                    scale: SIMD2<Float>(videoAspect / usableAspect, usableHeightFraction),
                    offset: SIMD2<Float>(0, yOffset)
                )
            } else {
                return AspectUniforms(
                    scale: SIMD2<Float>(1.0, (usableAspect / videoAspect) * usableHeightFraction),
                    offset: SIMD2<Float>(0, yOffset)
                )
            }
        }
    }
}
