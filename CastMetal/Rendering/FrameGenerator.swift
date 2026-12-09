import Foundation
import Metal
import MetalFX
import simd

enum FrameGenPauseReason: String, Sendable {
    case none
    case staticScene
    case cutscene
}

private struct WarpProtectionUniforms {
    var hudProtectionEnabled: Float
    var protectBottomLeft: Float
    var protectTopRight: Float
    var padding: Float = 0
}

/// Motion-compensated GPU frame generator supporting:
/// 1. Fast Metal optical-flow + bidirectional occlusion-aware warp compute shader (macOS 14+)
/// 2. HUD / Minimap anti-ghosting protection (automatic static-UI detection + corner safe zones)
/// 3. Cutscene letterbox detection & Static Scene auto-pause
/// 4. Optional `MTLFXFrameInterpolator` backend (macOS 26+)
final class FrameGenerator: @unchecked Sendable {
    private let device: MTLDevice
    private let flowPipeline: MTLComputePipelineState
    private let warpPipeline: MTLComputePipelineState
    private let motionReducePipeline: MTLComputePipelineState

    private var previousTexture: MTLTexture?
    private var currentTexture: MTLTexture?
    private var motionTexture: MTLTexture?
    private var synthesizedTexture: MTLTexture?
    // 256 motion cells + 16 top-bar luma + 16 bottom-bar luma + 16 center luma = 304 floats
    private var analysisSummaryBuffer: MTLBuffer?

    private var metalFXInterpolatorBox: AnyObject?
    private var metalFXNeedsHistoryReset = true
    private var flatDepthTexture: MTLTexture?

    private var configuredWidth: Int = 0
    private var configuredHeight: Int = 0
    private var configuredPixelFormat: MTLPixelFormat = .rgba16Float
    private var hasPreviousFrame = false
    private(set) var lastMeanMotion: Float = 0

    static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct WarpProtectionUniforms {
        float hudProtectionEnabled;
        float protectBottomLeft;
        float protectTopRight;
        float padding;
    };

    inline float luma(float3 rgb) {
        return dot(rgb, float3(0.2126, 0.7152, 0.0722));
    }

    kernel void computeOpticalFlow(
        texture2d<float, access::sample> prevTex [[texture(0)]],
        texture2d<float, access::sample> currTex [[texture(1)]],
        texture2d<float, access::write> flowTex [[texture(2)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= flowTex.get_width() || gid.y >= flowTex.get_height()) {
            return;
        }

        constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
        float2 flowSize = float2(flowTex.get_width(), flowTex.get_height());
        float2 uv = (float2(gid) + 0.5) / flowSize;
        float2 stepUV = 1.0 / flowSize;

        float sxx = 0.0, syy = 0.0, sxy = 0.0;
        float sxt = 0.0, syt = 0.0;

        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                float2 p = uv + float2(dx, dy) * stepUV;
                float c0 = luma(prevTex.sample(s, p).rgb);
                float c1 = luma(currTex.sample(s, p).rgb);

                float ix = 0.5 * (
                    (luma(currTex.sample(s, p + float2(stepUV.x, 0.0)).rgb) -
                     luma(currTex.sample(s, p - float2(stepUV.x, 0.0)).rgb)) +
                    (luma(prevTex.sample(s, p + float2(stepUV.x, 0.0)).rgb) -
                     luma(prevTex.sample(s, p - float2(stepUV.x, 0.0)).rgb))
                ) * 0.5;

                float iy = 0.5 * (
                    (luma(currTex.sample(s, p + float2(0.0, stepUV.y)).rgb) -
                     luma(currTex.sample(s, p - float2(0.0, stepUV.y)).rgb)) +
                    (luma(prevTex.sample(s, p + float2(0.0, stepUV.y)).rgb) -
                     luma(prevTex.sample(s, p - float2(0.0, stepUV.y)).rgb))
                ) * 0.5;

                float it = c1 - c0;

                sxx += ix * ix;
                syy += iy * iy;
                sxy += ix * iy;
                sxt += ix * it;
                syt += iy * it;
            }
        }

        float reg = 0.015;
        sxx += reg;
        syy += reg;
        float det = sxx * syy - sxy * sxy;

        float2 flowPixels = float2(0.0);
        if (abs(det) > 1e-5) {
            flowPixels.x = (-syy * sxt + sxy * syt) / det;
            flowPixels.y = ( sxy * sxt - sxx * syt) / det;
        }

        flowPixels = clamp(flowPixels, float2(-6.0), float2(6.0));
        float2 flowUV = flowPixels * stepUV;
        flowTex.write(float4(flowUV, 0.0, 0.0), gid);
    }

    // Reduces optical flow magnitude (256 cells) + letterbox bar luma (48 samples)
    // for zero-stall static-scene and cutscene auto-pause detection.
    kernel void reduceMotionAndLetterbox(
        texture2d<float, access::sample> flowTex [[texture(0)]],
        texture2d<float, access::sample> currTex [[texture(1)]],
        device float *summary [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= 16 || gid.y >= 16) return;
        constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
        float2 uv = (float2(gid) + 0.5) / 16.0;
        float2 v = flowTex.sample(s, uv).rg;
        summary[gid.y * 16 + gid.x] = length(v);

        if (gid.y == 0) {
            float x = (float(gid.x) + 0.5) / 16.0;
            summary[256 + gid.x] = luma(currTex.sample(s, float2(x, 0.035)).rgb);
            summary[272 + gid.x] = luma(currTex.sample(s, float2(x, 0.965)).rgb);
            summary[288 + gid.x] = luma(currTex.sample(s, float2(x, 0.500)).rgb);
        }
    }

    // Bidirectional motion-compensated synthesis at t = 0.5 with HUD/minimap anti-ghosting protection.
    kernel void synthesizeIntermediateFrame(
        texture2d<float, access::sample> prevTex [[texture(0)]],
        texture2d<float, access::sample> currTex [[texture(1)]],
        texture2d<float, access::sample> flowTex [[texture(2)]],
        texture2d<float, access::write> outTex [[texture(3)]],
        constant WarpProtectionUniforms &prot [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) {
            return;
        }

        constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
        float2 outSize = float2(outTex.get_width(), outTex.get_height());
        float2 uv = (float2(gid) + 0.5) / outSize;

        float3 currRaw = currTex.sample(s, uv).rgb;
        float3 prevRaw = prevTex.sample(s, uv).rgb;
        float2 flow = flowTex.sample(s, uv).rg;

        // 1. Optional corner safe-zone masks (e.g. GTA minimap bottom-left, wanted/ammo top-right)
        float hudMask = 0.0;
        if (prot.protectBottomLeft > 0.5) {
            float mx = 1.0 - smoothstep(0.20, 0.25, uv.x);
            float my = smoothstep(0.68, 0.73, uv.y);
            hudMask = max(hudMask, mx * my);
        }
        if (prot.protectTopRight > 0.5) {
            float mx = smoothstep(0.75, 0.80, uv.x);
            float my = 1.0 - smoothstep(0.18, 0.23, uv.y);
            hudMask = max(hudMask, mx * my);
        }

        // 2. Automatic static-UI anti-ghosting: if pixel barely changed between frames while
        // local optical flow is moving, treat it as a fixed HUD element (subtitles, reticle, icons).
        if (prot.hudProtectionEnabled > 0.5) {
            float temporalDiff = length(currRaw - prevRaw);
            float flowMag = length(flow);
            float staticUI = (1.0 - smoothstep(0.008, 0.028, temporalDiff)) * smoothstep(0.0015, 0.006, flowMag);
            hudMask = max(hudMask, staticUI);
        }

        // Warp prev forward and curr backward
        float3 prevWarped = prevTex.sample(s, clamp(uv - 0.5 * flow, 0.0, 1.0)).rgb;
        float3 currWarped = currTex.sample(s, clamp(uv + 0.5 * flow, 0.0, 1.0)).rgb;

        float diff = length(prevWarped - currWarped);
        float cutWeight = smoothstep(0.18, 0.45, diff);
        float3 interpolated = mix(0.5 * (prevWarped + currWarped), currRaw, cutWeight);

        // Keep protected HUD pixels completely sharp and artifact-free
        float3 finalRGB = mix(interpolated, currRaw, hudMask);
        outTex.write(float4(finalRGB, 1.0), gid);
    }
    """

    init?(device: MTLDevice) {
        guard let library = try? device.makeLibrary(source: Self.shaderSource, options: nil),
              let flowFn = library.makeFunction(name: "computeOpticalFlow"),
              let reduceFn = library.makeFunction(name: "reduceMotionAndLetterbox"),
              let warpFn = library.makeFunction(name: "synthesizeIntermediateFrame"),
              let flowPipeline = try? device.makeComputePipelineState(function: flowFn),
              let motionReducePipeline = try? device.makeComputePipelineState(function: reduceFn),
              let warpPipeline = try? device.makeComputePipelineState(function: warpFn) else {
            return nil
        }

        self.device = device
        self.flowPipeline = flowPipeline
        self.motionReducePipeline = motionReducePipeline
        self.warpPipeline = warpPipeline
        self.analysisSummaryBuffer = device.makeBuffer(
            length: 304 * MemoryLayout<Float>.stride,
            options: .storageModeShared
        )
    }

    static func isStaticScene(meanMotion: Float, threshold: Float) -> Bool {
        threshold > 0.00001 && meanMotion < threshold
    }

    /// Computes the mean motion of the top ~10% most active cells so localized movement
    /// (e.g. characters, cars, or webcam subject against a static background) does not
    /// falsely trigger Static Scene Auto-Pause.
    static func activeRegionMotion(from cells: UnsafePointer<Float>, count: Int = 256) -> Float {
        guard count > 0 else { return 0 }
        var values = Array(UnsafeBufferPointer(start: cells, count: count))
        values.sort(by: >)
        let topCount = max(1, count / 10)
        var sum: Float = 0
        for i in 0..<topCount {
            sum += values[i]
        }
        return sum / Float(topCount)
    }

    static func isLetterboxedCutscene(topBarLuma: Float, bottomBarLuma: Float, centerLuma: Float) -> Bool {
        topBarLuma < 0.035 && bottomBarLuma < 0.035 && centerLuma > 0.08
    }

    func resetHistory() {
        hasPreviousFrame = false
        metalFXNeedsHistoryReset = true
        lastMeanMotion = 0
    }

    func prepareCurrentFrameTarget(width: Int, height: Int, pixelFormat: MTLPixelFormat) -> MTLTexture? {
        if width != configuredWidth || height != configuredHeight || pixelFormat != configuredPixelFormat {
            reallocateTextures(width: width, height: height, pixelFormat: pixelFormat)
        }
        if hasPreviousFrame {
            swap(&previousTexture, &currentTexture)
        }
        return currentTexture
    }

    /// Encodes optical flow + intermediate frame synthesis at `t - 0.5`.
    func encodeSynthesis(
        commandBuffer: MTLCommandBuffer,
        settings: RenderSettings
    ) -> (texture: MTLTexture?, pauseReason: FrameGenPauseReason) {
        defer { hasPreviousFrame = true }

        guard hasPreviousFrame,
              let prevTex = previousTexture,
              let currTex = currentTexture,
              let flowTex = motionTexture,
              let outTex = synthesizedTexture,
              let summaryBuf = analysisSummaryBuffer else {
            return (nil, .none)
        }

        // Zero-stall readback of previous frame's motion & letterbox analysis
        let ptr = summaryBuf.contents().assumingMemoryBound(to: Float.self)
        let activeMotion = Self.activeRegionMotion(from: ptr, count: 256)
        lastMeanMotion = activeMotion

        var topSum: Float = 0
        var bottomSum: Float = 0
        var centerSum: Float = 0
        for i in 0..<16 {
            topSum += ptr[256 + i]
            bottomSum += ptr[272 + i]
            centerSum += ptr[288 + i]
        }
        let topLuma = topSum / 16.0
        let bottomLuma = bottomSum / 16.0
        let centerLuma = centerSum / 16.0

        // Always update optical flow + letterbox analysis so resume is instant
        if let flowEncoder = commandBuffer.makeComputeCommandEncoder() {
            flowEncoder.setComputePipelineState(flowPipeline)
            flowEncoder.setTexture(prevTex, index: 0)
            flowEncoder.setTexture(currTex, index: 1)
            flowEncoder.setTexture(flowTex, index: 2)
            dispatch2D(encoder: flowEncoder, pipeline: flowPipeline, width: flowTex.width, height: flowTex.height)

            flowEncoder.setComputePipelineState(motionReducePipeline)
            flowEncoder.setTexture(flowTex, index: 0)
            flowEncoder.setTexture(currTex, index: 1)
            flowEncoder.setBuffer(summaryBuf, offset: 0, index: 0)
            dispatch2D(encoder: flowEncoder, pipeline: motionReducePipeline, width: 16, height: 16)
            flowEncoder.endEncoding()
        }

        // 1. Cutscene Letterbox Auto-Pause
        if settings.cutsceneAutoPauseEnabled,
           Self.isLetterboxedCutscene(topBarLuma: topLuma, bottomBarLuma: bottomLuma, centerLuma: centerLuma) {
            return (nil, .cutscene)
        }

        // 2. Static Scene Auto-Pause
        if Self.isStaticScene(meanMotion: activeMotion, threshold: settings.staticSceneThreshold) {
            return (nil, .staticScene)
        }

        // 3. Optional macOS 26+ MetalFX Frame Interpolator path
        if settings.frameGenBackend == .metalFX,
           encodeMetalFXInterpolation(
               commandBuffer: commandBuffer,
               prevTex: prevTex,
               currTex: currTex,
               flowTex: flowTex,
               outTex: outTex
           ) {
            return (outTex, .none)
        }

        // 4. Primary bidirectional motion-compensated Metal warp with HUD anti-ghosting
        var prot = WarpProtectionUniforms(
            hudProtectionEnabled: settings.hudProtectionEnabled ? 1.0 : 0.0,
            protectBottomLeft: settings.protectBottomLeftHUD ? 1.0 : 0.0,
            protectTopRight: settings.protectTopRightHUD ? 1.0 : 0.0
        )

        if let warpEncoder = commandBuffer.makeComputeCommandEncoder() {
            warpEncoder.setComputePipelineState(warpPipeline)
            warpEncoder.setTexture(prevTex, index: 0)
            warpEncoder.setTexture(currTex, index: 1)
            warpEncoder.setTexture(flowTex, index: 2)
            warpEncoder.setTexture(outTex, index: 3)
            warpEncoder.setBytes(&prot, length: MemoryLayout<WarpProtectionUniforms>.stride, index: 0)
            dispatch2D(encoder: warpEncoder, pipeline: warpPipeline, width: outTex.width, height: outTex.height)
            warpEncoder.endEncoding()
        }

        return (outTex, .none)
    }

    private func encodeMetalFXInterpolation(
        commandBuffer: MTLCommandBuffer,
        prevTex: MTLTexture,
        currTex: MTLTexture,
        flowTex: MTLTexture,
        outTex: MTLTexture
    ) -> Bool {
        if #available(macOS 26.0, *) {
            guard MTLFXFrameInterpolatorDescriptor.supportsDevice(device) else { return false }

            if metalFXInterpolatorBox == nil {
                let desc = MTLFXFrameInterpolatorDescriptor()
                desc.colorTextureFormat = currTex.pixelFormat
                desc.outputTextureFormat = outTex.pixelFormat
                desc.depthTextureFormat = .r32Float
                desc.motionTextureFormat = flowTex.pixelFormat
                desc.inputWidth = flowTex.width
                desc.inputHeight = flowTex.height
                desc.outputWidth = outTex.width
                desc.outputHeight = outTex.height
                metalFXInterpolatorBox = desc.makeFrameInterpolator(device: device)
                metalFXNeedsHistoryReset = true
            }

            guard let interpolator = metalFXInterpolatorBox as? MTLFXFrameInterpolator,
                  let depthTex = flatDepthTexture else {
                return false
            }

            interpolator.prevColorTexture = prevTex
            interpolator.colorTexture = currTex
            interpolator.motionTexture = flowTex
            interpolator.depthTexture = depthTex
            interpolator.outputTexture = outTex
            interpolator.motionVectorScaleX = Float(outTex.width)
            interpolator.motionVectorScaleY = Float(outTex.height)
            interpolator.deltaTime = 1.0 / 60.0
            interpolator.nearPlane = 0.1
            interpolator.farPlane = 1000.0
            interpolator.fieldOfView = 60.0
            interpolator.aspectRatio = Float(outTex.width) / Float(max(1, outTex.height))
            interpolator.isDepthReversed = false
            interpolator.shouldResetHistory = metalFXNeedsHistoryReset
            metalFXNeedsHistoryReset = false
            interpolator.encode(commandBuffer: commandBuffer)
            return true
        }
        return false
    }

    private func reallocateTextures(width: Int, height: Int, pixelFormat: MTLPixelFormat) {
        configuredWidth = width
        configuredHeight = height
        configuredPixelFormat = pixelFormat
        hasPreviousFrame = false
        metalFXInterpolatorBox = nil
        metalFXNeedsHistoryReset = true

        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: width,
            height: height,
            mipmapped: false
        )
        colorDesc.usage = [.shaderRead, .shaderWrite, .renderTarget]
        colorDesc.storageMode = .private

        previousTexture = device.makeTexture(descriptor: colorDesc)
        currentTexture = device.makeTexture(descriptor: colorDesc)
        synthesizedTexture = device.makeTexture(descriptor: colorDesc)

        let flowWidth = max(16, width / 4)
        let flowHeight = max(16, height / 4)
        let flowDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rg16Float,
            width: flowWidth,
            height: flowHeight,
            mipmapped: false
        )
        flowDesc.usage = [.shaderRead, .shaderWrite]
        flowDesc.storageMode = .private
        motionTexture = device.makeTexture(descriptor: flowDesc)

        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float,
            width: flowWidth,
            height: flowHeight,
            mipmapped: false
        )
        depthDesc.usage = [.shaderRead]
        depthDesc.storageMode = .shared
        if let depth = device.makeTexture(descriptor: depthDesc) {
            let ones = [Float](repeating: 0.5, count: flowWidth * flowHeight)
            ones.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    depth.replace(
                        region: MTLRegionMake2D(0, 0, flowWidth, flowHeight),
                        mipmapLevel: 0,
                        withBytes: base,
                        bytesPerRow: flowWidth * MemoryLayout<Float>.stride
                    )
                }
            }
            flatDepthTexture = depth
        }
    }

    private func dispatch2D(
        encoder: MTLComputeCommandEncoder,
        pipeline: MTLComputePipelineState,
        width: Int,
        height: Int
    ) {
        let w = pipeline.threadExecutionWidth
        let h = max(1, pipeline.maxTotalThreadsPerThreadgroup / w)
        let threadsPerGroup = MTLSize(width: w, height: h, depth: 1)
        let threadsPerGrid = MTLSize(width: width, height: height, depth: 1)
        encoder.dispatchThreads(threadsPerGrid, threadsPerThreadgroup: threadsPerGroup)
    }
}
