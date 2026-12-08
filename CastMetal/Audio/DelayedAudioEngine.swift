@preconcurrency import AVFoundation
import CoreMedia
import Foundation
import os

/// Thread-safe stereo Float32 ring buffer with configurable millisecond delay
/// for keeping capture audio synchronized with interpolated video frames.
final class AudioDelayRingBuffer: @unchecked Sendable {
    let sampleRate: Double
    private let capacityFrames: Int
    private let mask: Int

    private struct State {
        var left: [Float]
        var right: [Float]
        var writeIndex: Int = 0
        var readIndex: Int = 0
        var delayMs: Double = 0.0
        var gain: Float = 1.0
        var hasPrimed: Bool = false
    }

    private let lock: OSAllocatedUnfairLock<State>

    init(sampleRate: Double = 48_000, capacityPowerOfTwo: Int = 65_536) {
        precondition(capacityPowerOfTwo > 0 && (capacityPowerOfTwo & (capacityPowerOfTwo - 1)) == 0)
        self.sampleRate = sampleRate
        self.capacityFrames = capacityPowerOfTwo
        self.mask = capacityPowerOfTwo - 1
        self.lock = OSAllocatedUnfairLock(
            initialState: State(
                left: [Float](repeating: 0, count: capacityPowerOfTwo),
                right: [Float](repeating: 0, count: capacityPowerOfTwo)
            )
        )
    }

    var delayMs: Double {
        get { lock.withLock { $0.delayMs } }
        set {
            let clamped = max(0, min(250, newValue))
            lock.withLock { state in
                state.delayMs = clamped
                // Re-anchor read pointer on next pull to match new delay
                let targetDelay = Int((clamped / 1000.0) * sampleRate)
                let buffered = state.writeIndex - state.readIndex
                if buffered > 0 {
                    let desiredRead = state.writeIndex - max(targetDelay, 512)
                    if desiredRead <= state.writeIndex && (state.writeIndex - desiredRead) < capacityFrames {
                        state.readIndex = max(0, desiredRead)
                    }
                }
            }
        }
    }

    var gain: Float {
        get { lock.withLock { $0.gain } }
        set {
            let clamped = max(0, min(1, newValue))
            lock.withLock { $0.gain = clamped }
        }
    }

    func reset() {
        lock.withLock { state in
            state.writeIndex = 0
            state.readIndex = 0
            state.hasPrimed = false
        }
    }

    func writeStereo(left: UnsafePointer<Float>, right: UnsafePointer<Float>, frameCount: Int) {
        guard frameCount > 0 else { return }
        lock.withLockUnchecked { state in
            for i in 0..<frameCount {
                let idx = state.writeIndex & mask
                state.left[idx] = left[i]
                state.right[idx] = right[i]
                state.writeIndex &+= 1
            }
            // Prevent unread backlog from exceeding capacity
            let maxBuffered = capacityFrames - 1024
            if (state.writeIndex - state.readIndex) > maxBuffered {
                state.readIndex = state.writeIndex - maxBuffered
            }
        }
    }

    func writeInterleavedStereo(_ samples: UnsafePointer<Float>, frameCount: Int) {
        guard frameCount > 0 else { return }
        lock.withLockUnchecked { state in
            for i in 0..<frameCount {
                let idx = state.writeIndex & mask
                state.left[idx] = samples[i * 2]
                state.right[idx] = samples[i * 2 + 1]
                state.writeIndex &+= 1
            }
            let maxBuffered = capacityFrames - 1024
            if (state.writeIndex - state.readIndex) > maxBuffered {
                state.readIndex = state.writeIndex - maxBuffered
            }
        }
    }

    func writeMono(_ samples: UnsafePointer<Float>, frameCount: Int) {
        guard frameCount > 0 else { return }
        lock.withLockUnchecked { state in
            for i in 0..<frameCount {
                let idx = state.writeIndex & mask
                let s = samples[i]
                state.left[idx] = s
                state.right[idx] = s
                state.writeIndex &+= 1
            }
            let maxBuffered = capacityFrames - 1024
            if (state.writeIndex - state.readIndex) > maxBuffered {
                state.readIndex = state.writeIndex - maxBuffered
            }
        }
    }

    func readStereo(
        intoLeft leftOut: UnsafeMutablePointer<Float>,
        right rightOut: UnsafeMutablePointer<Float>,
        frameCount: Int
    ) {
        guard frameCount > 0 else { return }
        lock.withLockUnchecked { state in
            let targetDelayFrames = Int((state.delayMs / 1000.0) * sampleRate)
            // Keep a minimal jitter cushion (~6ms at 48kHz) when delayMs == 0
            let minTarget = max(targetDelayFrames, 256)
            let available = state.writeIndex - state.readIndex

            if !state.hasPrimed {
                if available < minTarget + frameCount {
                    leftOut.initialize(repeating: 0, count: frameCount)
                    rightOut.initialize(repeating: 0, count: frameCount)
                    return
                }
                state.readIndex = state.writeIndex - (minTarget + frameCount)
                state.hasPrimed = true
            }

            let currentAvailable = state.writeIndex - state.readIndex
            // Gentle drift guard: if clock drift exceeds ±40ms from target, re-center
            let driftTolerance = Int(0.04 * sampleRate) + frameCount
            if currentAvailable > minTarget + driftTolerance {
                state.readIndex = state.writeIndex - (minTarget + frameCount)
            }

            let readable = max(0, min(frameCount, state.writeIndex - state.readIndex))
            let g = state.gain

            for i in 0..<readable {
                let idx = state.readIndex & mask
                leftOut[i] = state.left[idx] * g
                rightOut[i] = state.right[idx] * g
                state.readIndex &+= 1
            }

            if readable < frameCount {
                for i in readable..<frameCount {
                    leftOut[i] = 0
                    rightOut[i] = 0
                }
                // Re-prime cleanly if input stalled
                state.hasPrimed = false
            }
        }
    }
}

/// Routes `AVCaptureAudioDataOutput` PCM buffers through `AudioDelayRingBuffer`
/// and `AVAudioEngine` to the Mac's default speakers with 0–250ms sync offset.
final class DelayedAudioEngine: @unchecked Sendable {
    let ringBuffer: AudioDelayRingBuffer
    private let engine = AVAudioEngine()
    private var sourceNode: AVAudioSourceNode?
    private let engineLock = OSAllocatedUnfairLock<Bool>(initialState: false)

    init(sampleRate: Double = 48_000) {
        self.ringBuffer = AudioDelayRingBuffer(sampleRate: sampleRate)
    }

    var delayMs: Double {
        get { ringBuffer.delayMs }
        set { ringBuffer.delayMs = newValue }
    }

    var gain: Float {
        get { ringBuffer.gain }
        set { ringBuffer.gain = newValue }
    }

    func start() {
        engineLock.withLock { isRunning in
            guard !isRunning else { return }
            ringBuffer.reset()

            let format = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: ringBuffer.sampleRate,
                channels: 2,
                interleaved: false
            )!

            let buffer = self.ringBuffer
            let node = AVAudioSourceNode(format: format) { _, _, frameCount, audioBufferList -> OSStatus in
                let abl = UnsafeMutableAudioBufferListPointer(audioBufferList)
                guard abl.count >= 2,
                      let leftPtr = abl[0].mData?.assumingMemoryBound(to: Float.self),
                      let rightPtr = abl[1].mData?.assumingMemoryBound(to: Float.self) else {
                    return noErr
                }
                buffer.readStereo(intoLeft: leftPtr, right: rightPtr, frameCount: Int(frameCount))
                return noErr
            }

            engine.attach(node)
            engine.connect(node, to: engine.mainMixerNode, format: format)
            self.sourceNode = node

            do {
                try engine.start()
                isRunning = true
            } catch {
                engine.detach(node)
                self.sourceNode = nil
            }
        }
    }

    func stop() {
        engineLock.withLock { isRunning in
            guard isRunning else { return }
            engine.stop()
            if let sourceNode {
                engine.detach(sourceNode)
                self.sourceNode = nil
            }
            ringBuffer.reset()
            isRunning = false
        }
    }

    /// Ingests Float32 PCM samples from `AVCaptureAudioDataOutput`.
    func enqueue(sampleBuffer: CMSampleBuffer) {
        guard let formatDesc = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(formatDesc) else {
            return
        }
        let asbd = asbdPtr.pointee
        let frameCount = CMSampleBufferGetNumSamples(sampleBuffer)
        guard frameCount > 0 else { return }

        var blockBuffer: CMBlockBuffer?
        var bufferListSizeNeeded = 0
        CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: &bufferListSizeNeeded,
            bufferListOut: nil,
            bufferListSize: 0,
            blockBufferAllocator: nil,
            blockBufferMemoryAllocator: nil,
            flags: 0,
            blockBufferOut: nil
        )
        guard bufferListSizeNeeded > 0 else { return }

        let rawMemory = UnsafeMutableRawPointer.allocate(
            byteCount: bufferListSizeNeeded,
            alignment: MemoryLayout<AudioBufferList>.alignment
        )
        defer { rawMemory.deallocate() }

        let ablPtr = rawMemory.assumingMemoryBound(to: AudioBufferList.self)
        let status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: nil,
            bufferListOut: ablPtr,
            bufferListSize: bufferListSizeNeeded,
            blockBufferAllocator: kCFAllocatorDefault,
            blockBufferMemoryAllocator: kCFAllocatorDefault,
            flags: kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
            blockBufferOut: &blockBuffer
        )
        guard status == noErr else { return }

        let abl = UnsafeMutableAudioBufferListPointer(ablPtr)
        let isFloat = (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0
        let isNonInterleaved = (asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0

        guard isFloat else { return }

        if isNonInterleaved {
            if abl.count >= 2,
               let left = abl[0].mData?.assumingMemoryBound(to: Float.self),
               let right = abl[1].mData?.assumingMemoryBound(to: Float.self) {
                ringBuffer.writeStereo(left: left, right: right, frameCount: frameCount)
            } else if abl.count == 1,
                      let mono = abl[0].mData?.assumingMemoryBound(to: Float.self) {
                ringBuffer.writeMono(mono, frameCount: frameCount)
            }
        } else if let data = abl[0].mData?.assumingMemoryBound(to: Float.self) {
            if asbd.mChannelsPerFrame >= 2 {
                ringBuffer.writeInterleavedStereo(data, frameCount: frameCount)
            } else {
                ringBuffer.writeMono(data, frameCount: frameCount)
            }
        }
    }
}
