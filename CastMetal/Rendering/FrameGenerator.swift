import Foundation
import Metal
import MetalFX
import simd

/// Motion-compensated GPU frame generator supporting:
/// 1. Fast Metal optical-flow + bidirectional occlusion-aware warp compute shader (macOS 14+)
/// 2. Optional `MTLFXFrameInterpolator` backend (macOS 26+)
/// 3. Automatic static-scene detection to pause interpolation on menus/HUDs.
final class FrameGenerator: @unchecked Sendable {
    private let device: MTLDevice
    private let flowPipeline: MTLComputePipelineState
    private let warpPipeline: MTLComputePipelineState
    private let motionReducePipeline: MTLComputePipelineState

    // 2-frame texture history
    private var previousTexture: MTLTexture?
    private var currentTexture: MTLTexture?
    private var motionTexture: MTLTexture?
    private var synthesizedTexture: MTLTexture?
    private var motionSummaryBuffer: MTLBuffer?

    // Optional macOS 26+ MetalFX frame interpolator (type-erased for macOS 14 deployment target)
    private var metalFXInterpolatorBox: AnyObject?
    private var flatDepthTexture: MTLTexture?

    private var configuredWidth: Int = 0
    private var configuredHeight: Int = 0
    private var configuredPixelFormat: MTLPixelFormat = .bgra8Unorm
    private var hasPreviousFrame = false
    private(set) var lastMeanMotion: Float = 0

    static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    inline float luma(float3 rgb) {
        return dot(rgb, float3(0.2126, 0.7152, 0.0722));
    }

    // Computes dense 2D optical flow (in normalized UV units) on a quarter-res grid
    // using a 5x5 Lucas-Kanade structure tensor for low-latency Apple Silicon execution.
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

        // Tikhonov regularization for numerical stability on flat regions / menus
        float reg = 0.015;
        sxx += reg;
        syy += reg;
        float det = sxx * syy - sxy * sxy;

        float2 flowPixels = float2(0.0);
        if (abs(det) > 1e-5) {
            flowPixels.x = (-syy * sxt + sxy * syt) / det;
            flowPixels.y = ( sxy * sxt - sxx * syt) / det;
        }

        // Clamp extreme displacements to prevent tearing on hard scene cuts
        flowPixels = clamp(flowPixels, float2(-6.0), float2(6.0));
        float2 flowUV = flowPixels * stepUV;
        flowTex.write(float4(flowUV, 0.0, 0.0), gid);
    }

    // Reduces optical flow magnitude into a 16x16 grid for zero-stall static-scene detection.
    kernel void reduceMotionMagnitude(
        texture2d<float, access::sample> flowTex [[texture(0)]],
        device float *summary [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= 16 || gid.y >= 16) return;
        constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
        float2 uv = (float2(gid) + 0.5) / 16.0;
        float2 v = flowTex.sample(s, uv).rg;
        summary[gid.y * 16 + gid.x] = length(v);
    }

    // Bidirectional motion-compensated synthesis at t = 0.5 with occlusion-aware blending.
    kernel void synthesizeIntermediateFrame(
        texture2d<float, access::sample> prevTex [[texture(0)]],
        texture2d<float, access::sample> currTex [[texture(1)]],
        texture2d<float, access::sample> flowTex [[texture(2)]],
        texture2d<float, access::write> outTex [[texture(3)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) {
            return;
        }

        constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
        float2 outSize = float2(outTex.get_width(), outTex.get_height());
        float2 uv = (float2(gid) + 0.5) / outSize;

        float2 flow = flowTex.sample(s, uv).rg;

        // Warp prev forward by +0.5*flow and curr backward by -0.5*flow
        float3 prevWarped = prevTex.sample(s, clamp(uv - 0.5 * flow, 0.0, 1.0)).rgb;
        float3 currWarped = currTex.sample(s, clamp(uv + 0.5 * flow, 0.0, 1.0)).rgb;

        // Photometric consistency check: if warped samples disagree strongly (scene cut / disocclusion),
        // bias gracefully toward the newer frame to prevent ghosting.
        float diff = length(prevWarped - currWarped);
        float cutWeight = smoothstep(0.18, 0.45, diff);
        float3 blended = mix(0.5 * (prevWarped + currWarped), currTex.sample(s, uv).rgb, cutWeight);

        outTex.write(float4(blended, 1.0), gid);
    }
    """

    init?(device: MTLDevice) {
        guard let library = try? device.makeLibrary(source: Self.shaderSource, options: nil),
              let flowFn = library.makeFunction(name: "computeOpticalFlow"),
              let reduceFn = library.makeFunction(name: "reduceMotionMagnitude"),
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
        self.motionSummaryBuffer = device.makeBuffer(
            length: 256 * MemoryLayout<Float>.stride,
            options: .storageModeShared
        )
    }

    static func isStaticScene(meanMotion: Float, threshold: Float) -> Bool {
        meanMotion < max(0, threshold)
    }

    func resetHistory() {
        hasPreviousFrame = false
        lastMeanMotion = 0
    }

    /// Prepares pooled history and optical-flow textures for the incoming frame size.
    /// Returns the target `MTLTexture` into which Pass 1 should write the current color-corrected frame.
    func prepareCurrentFrameTarget(width: Int, height: Int, pixelFormat: MTLPixelFormat) -> MTLTexture? {
        if width != configuredWidth || height != configuredHeight || pixelFormat != configuredPixelFormat {
            reallocateTextures(width: width, height: height, pixelFormat: pixelFormat)
        }

        // Swap previous <-> current so current becomes previous for the next frame
        if hasPreviousFrame {
            swap(&previousTexture, &currentTexture)
        }
        return currentTexture
    }

    /// Encodes optical flow + intermediate frame synthesis at `t - 0.5`.
    /// Returns `(synthesizedTexture, isStaticPaused)`.
    func encodeSynthesis(
        commandBuffer: MTLCommandBuffer,
        settings: RenderSettings
    ) -> (texture: MTLTexture?, isStaticPaused: Bool) {
        defer { hasPreviousFrame = true }

        guard hasPreviousFrame,
              let prevTex = previousTexture,
              let currTex = currentTexture,
              let flowTex = motionTexture,
              let outTex = synthesizedTexture,
              let summaryBuf = motionSummaryBuffer else {
            return (nil, false)
        }

        // Read previous frame's reduced motion magnitude without stalling the GPU
        let ptr = summaryBuf.contents().assumingMemoryBound(to: Float.self)
        var sum: Float = 0
        for i in 0..<256 {
            sum += ptr[i]
        }
        let meanMotion = sum / 256.0
        lastMeanMotion = meanMotion

        // Always update optical flow + motion summary so static scenes resume instantly when motion returns
        if let flowEncoder = commandBuffer.makeComputeCommandEncoder() {
            flowEncoder.setComputePipelineState(flowPipeline)
            flowEncoder.setTexture(prevTex, index: 0)
            flowEncoder.setTexture(currTex, index: 1)
            flowEncoder.setTexture(flowTex, index: 2)
            dispatch2D(encoder: flowEncoder, pipeline: flowPipeline, width: flowTex.width, height: flowTex.height)

            flowEncoder.setComputePipelineState(motionReducePipeline)
            flowEncoder.setTexture(flowTex, index: 0)
            flowEncoder.setBuffer(summaryBuf, offset: 0, index: 0)
            dispatch2D(encoder: flowEncoder, pipeline: motionReducePipeline, width: 16, height: 16)
            flowEncoder.endEncoding()
        }

        // Static Scene Auto-Pause: skip frame synthesis on menus / loading screens
        if Self.isStaticScene(meanMotion: meanMotion, threshold: settings.staticSceneThreshold) {
            return (nil, true)
        }

        // Optional macOS 26+ MetalFX Frame Interpolator path
        if settings.frameGenBackend == .metalFX,
           encodeMetalFXInterpolation(
               commandBuffer: commandBuffer,
               prevTex: prevTex,
               currTex: currTex,
               flowTex: flowTex,
               outTex: outTex
           ) {
            return (outTex, false)
        }

        // Primary bidirectional motion-compensated Metal warp shader
        if let warpEncoder = commandBuffer.makeComputeCommandEncoder() {
            warpEncoder.setComputePipelineState(warpPipeline)
            warpEncoder.setTexture(prevTex, index: 0)
            warpEncoder.setTexture(currTex, index: 1)
            warpEncoder.setTexture(flowTex, index: 2)
            warpEncoder.setTexture(outTex, index: 3)
            dispatch2D(encoder: warpEncoder, pipeline: warpPipeline, width: outTex.width, height: outTex.height)
            warpEncoder.endEncoding()
        }

        return (outTex, false)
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
            interpolator.shouldResetHistory = false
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

        // Flat depth texture for optional macOS 26+ MTLFXFrameInterpolator backend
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
