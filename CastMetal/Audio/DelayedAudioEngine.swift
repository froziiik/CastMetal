@preconcurrency import AVFoundation
import CoreAudio
import CoreMedia
import Foundation
import os

struct AudioOutputDevice: Identifiable, Hashable, Sendable {
    let uid: String
    let name: String
    let deviceID: AudioDeviceID

    var id: String { uid }
}

enum AudioOutputDeviceDiscovery {
    static func listOutputDevices() -> [AudioOutputDevice] {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )

        var dataSize: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(
            AudioObjectID(kAudioObjectSystemObject),
            &address,
            0,
            nil,
            &dataSize
        ) == noErr, dataSize > 0 else {
            return []
        }

        let count = Int(dataSize) / MemoryLayout<AudioDeviceID>.stride
        var deviceIDs = [AudioDeviceID](repeating: 0, count: count)
        guard AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &address,
            0,
            nil,
            &dataSize,
            &deviceIDs
        ) == noErr else {
            return []
        }

        var results: [AudioOutputDevice] = []
        for id in deviceIDs where hasOutputStreams(deviceID: id) {
            if let uid = stringProperty(deviceID: id, selector: kAudioDevicePropertyDeviceUID),
               let name = stringProperty(deviceID: id, selector: kAudioObjectPropertyName) {
                results.append(AudioOutputDevice(uid: uid, name: name, deviceID: id))
            }
        }
        return results.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    static func defaultOutputDeviceID() -> AudioDeviceID? {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var deviceID: AudioDeviceID = 0
        var size = UInt32(MemoryLayout<AudioDeviceID>.stride)
        let status = AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &address,
            0,
            nil,
            &size,
            &deviceID
        )
        return (status == noErr && deviceID != kAudioObjectUnknown) ? deviceID : nil
    }

    static func deviceID(forUID uid: String) -> AudioDeviceID? {
        listOutputDevices().first { $0.uid == uid }?.deviceID
    }

    private static func hasOutputStreams(deviceID: AudioDeviceID) -> Bool {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreamConfiguration,
            mScope: kAudioDevicePropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain
        )
        var dataSize: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(deviceID, &address, 0, nil, &dataSize) == noErr,
              dataSize > 0 else {
            return false
        }

        let raw = UnsafeMutableRawPointer.allocate(
            byteCount: Int(dataSize),
            alignment: MemoryLayout<AudioBufferList>.alignment
        )
        defer { raw.deallocate() }
        let ablPtr = raw.assumingMemoryBound(to: AudioBufferList.self)

        guard AudioObjectGetPropertyData(deviceID, &address, 0, nil, &dataSize, ablPtr) == noErr else {
            return false
        }

        let buffers = UnsafeMutableAudioBufferListPointer(ablPtr)
        return buffers.reduce(0) { $0 + Int($1.mNumberChannels) } > 0
    }

    private static func stringProperty(deviceID: AudioDeviceID, selector: AudioObjectPropertySelector) -> String? {
        var address = AudioObjectPropertyAddress(
            mSelector: selector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var cfStr: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.stride)
        let status = AudioObjectGetPropertyData(deviceID, &address, 0, nil, &size, &cfStr)
        guard status == noErr, let str = cfStr?.takeRetainedValue() else {
            return nil
        }
        return str as String
    }
}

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
        var peakLeft: Float = 0.0
        var peakRight: Float = 0.0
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
            state.peakLeft = 0
            state.peakRight = 0
        }
    }

    /// Returns normalized stereo peak levels (`0.0 ... 1.0` mapped from `-60 dB ... 0 dB`)
    /// and applies smooth decay for UI metering without extra MainActor work during gameplay.
    func sampleMeterLevels() -> (left: Float, right: Float) {
        lock.withLock { state in
            let l = Self.linearToMeter(state.peakLeft * state.gain)
            let r = Self.linearToMeter(state.peakRight * state.gain)
            state.peakLeft *= 0.72
            state.peakRight *= 0.72
            return (l, r)
        }
    }

    private static func linearToMeter(_ linear: Float) -> Float {
        guard linear > 1e-5 else { return 0 }
        let db = 20.0 * log10(linear)
        return max(0, min(1, (db + 60.0) / 60.0))
    }

    func writeStereo(left: UnsafePointer<Float>, right: UnsafePointer<Float>, frameCount: Int) {
        guard frameCount > 0 else { return }
        lock.withLockUnchecked { state in
            var pL = state.peakLeft
            var pR = state.peakRight
            for i in 0..<frameCount {
                let idx = state.writeIndex & mask
                let lv = left[i]
                let rv = right[i]
                state.left[idx] = lv
                state.right[idx] = rv
                let al = abs(lv)
                let ar = abs(rv)
                if al > pL { pL = al }
                if ar > pR { pR = ar }
                state.writeIndex &+= 1
            }
            state.peakLeft = pL
            state.peakRight = pR
            let maxBuffered = capacityFrames - 1024
            if (state.writeIndex - state.readIndex) > maxBuffered {
                state.readIndex = state.writeIndex - maxBuffered
            }
        }
    }

    func writeInterleavedStereo(_ samples: UnsafePointer<Float>, frameCount: Int) {
        guard frameCount > 0 else { return }
        lock.withLockUnchecked { state in
            var pL = state.peakLeft
            var pR = state.peakRight
            for i in 0..<frameCount {
                let idx = state.writeIndex & mask
                let lv = samples[i * 2]
                let rv = samples[i * 2 + 1]
                state.left[idx] = lv
                state.right[idx] = rv
                let al = abs(lv)
                let ar = abs(rv)
                if al > pL { pL = al }
                if ar > pR { pR = ar }
                state.writeIndex &+= 1
            }
            state.peakLeft = pL
            state.peakRight = pR
            let maxBuffered = capacityFrames - 1024
            if (state.writeIndex - state.readIndex) > maxBuffered {
                state.readIndex = state.writeIndex - maxBuffered
            }
        }
    }

    func writeMono(_ samples: UnsafePointer<Float>, frameCount: Int) {
        guard frameCount > 0 else { return }
        lock.withLockUnchecked { state in
            var pL = state.peakLeft
            for i in 0..<frameCount {
                let idx = state.writeIndex & mask
                let s = samples[i]
                state.left[idx] = s
                state.right[idx] = s
                let a = abs(s)
                if a > pL { pL = a }
                state.writeIndex &+= 1
            }
            state.peakLeft = pL
            state.peakRight = max(state.peakRight, pL)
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
/// and `AVAudioEngine` to the selected output device (headphones, speakers, DAC, or System Default)
/// with 0–250ms sync offset and automatic hot-plug recovery.
final class DelayedAudioEngine: @unchecked Sendable {
    let ringBuffer: AudioDelayRingBuffer
    private let engine = AVAudioEngine()
    private let eqNode = AVAudioUnitEQ(numberOfBands: 3)
    private let dynamicsNode = AVAudioUnitEffect(
        audioComponentDescription: AudioComponentDescription(
            componentType: kAudioUnitType_Effect,
            componentSubType: kAudioUnitSubType_DynamicsProcessor,
            componentManufacturer: kAudioUnitManufacturer_Apple,
            componentFlags: 0,
            componentFlagsMask: 0
        )
    )
    private var sourceNode: AVAudioSourceNode?
    private var configChangeObserver: NSObjectProtocol?

    private struct EngineState {
        var isRunning: Bool = false
        var outputDeviceUID: String?
        var eqPreset: AudioEQPreset = .flat
    }
    private let engineLock = OSAllocatedUnfairLock<EngineState>(initialState: EngineState())

    init(sampleRate: Double = 48_000) {
        self.ringBuffer = AudioDelayRingBuffer(sampleRate: sampleRate)
        configureEQBands()
        applyEQPresetInternal(.flat)
        self.configChangeObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange,
            object: engine,
            queue: nil
        ) { [weak self] _ in
            self?.handleConfigurationChange()
        }
    }

    deinit {
        if let configChangeObserver {
            NotificationCenter.default.removeObserver(configChangeObserver)
        }
    }

    var delayMs: Double {
        get { ringBuffer.delayMs }
        set { ringBuffer.delayMs = newValue }
    }

    var gain: Float {
        get { ringBuffer.gain }
        set { ringBuffer.gain = newValue }
    }

    func setOutputDevice(uid: String?) {
        let shouldRestart = engineLock.withLock { state -> Bool in
            guard state.outputDeviceUID != uid else { return false }
            state.outputDeviceUID = uid
            return state.isRunning
        }
        if shouldRestart {
            restartEngine()
        }
    }

    func setEQPreset(_ preset: AudioEQPreset) {
        engineLock.withLock { state in
            state.eqPreset = preset
            applyEQPresetInternal(preset)
        }
    }

    func start() {
        engineLock.withLock { state in
            guard !state.isRunning else { return }
            if startInternalLocked(outputDeviceUID: state.outputDeviceUID) {
                state.isRunning = true
            }
        }
    }

    func stop() {
        engineLock.withLock { state in
            guard state.isRunning else { return }
            stopInternalLocked()
            state.isRunning = false
        }
    }

    private func handleConfigurationChange() {
        let shouldRestart = engineLock.withLock { $0.isRunning }
        if shouldRestart {
            restartEngine()
        }
    }

    private func restartEngine() {
        engineLock.withLock { state in
            guard state.isRunning else { return }
            stopInternalLocked()
            state.isRunning = startInternalLocked(outputDeviceUID: state.outputDeviceUID)
        }
    }

    private func startInternalLocked(outputDeviceUID: String?) -> Bool {
        ringBuffer.reset()

        // Route AVAudioEngine's output unit to the chosen output device (or System Default)
        let targetDeviceID: AudioDeviceID?
        if let uid = outputDeviceUID, let resolved = AudioOutputDeviceDiscovery.deviceID(forUID: uid) {
            targetDeviceID = resolved
        } else {
            targetDeviceID = AudioOutputDeviceDiscovery.defaultOutputDeviceID()
        }

        if let audioUnit = engine.outputNode.audioUnit, var deviceID = targetDeviceID {
            AudioUnitSetProperty(
                audioUnit,
                kAudioOutputUnitProperty_CurrentDevice,
                kAudioUnitScope_Global,
                0,
                &deviceID,
                UInt32(MemoryLayout<AudioDeviceID>.stride)
            )
        }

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
        engine.attach(eqNode)
        engine.attach(dynamicsNode)
        engine.connect(node, to: eqNode, format: format)
        engine.connect(eqNode, to: dynamicsNode, format: format)
        engine.connect(dynamicsNode, to: engine.mainMixerNode, format: format)
        self.sourceNode = node

        do {
            try engine.start()
            return true
        } catch {
            engine.detach(node)
            engine.detach(eqNode)
            engine.detach(dynamicsNode)
            self.sourceNode = nil
            return false
        }
    }

    private func stopInternalLocked() {
        engine.stop()
        if let sourceNode {
            engine.detach(sourceNode)
            engine.detach(eqNode)
            engine.detach(dynamicsNode)
            self.sourceNode = nil
        }
        ringBuffer.reset()
    }

    private func configureEQBands() {
        let low = eqNode.bands[0]
        low.filterType = .lowShelf
        low.frequency = 80
        low.bandwidth = 1.0
        low.bypass = false

        let mid = eqNode.bands[1]
        mid.filterType = .parametric
        mid.frequency = 2_400
        mid.bandwidth = 1.2
        mid.bypass = false

        let high = eqNode.bands[2]
        high.filterType = .highShelf
        high.frequency = 9_500
        high.bandwidth = 1.0
        high.bypass = false
    }

    private func applyEQPresetInternal(_ preset: AudioEQPreset) {
        let low = eqNode.bands[0]
        let mid = eqNode.bands[1]
        let high = eqNode.bands[2]

        switch preset {
        case .flat:
            eqNode.bypass = true
            dynamicsNode.bypass = true

        case .nightMode:
            eqNode.bypass = false
            low.gain = -3.0
            mid.gain = 2.5
            high.gain = -1.0
            dynamicsNode.bypass = false
            // Compress dynamic peaks (explosions/gunshots) while boosting quiet dialogue
            AudioUnitSetParameter(dynamicsNode.audioUnit, kDynamicsProcessorParam_Threshold, kAudioUnitScope_Global, 0, -20.0, 0)
            AudioUnitSetParameter(dynamicsNode.audioUnit, kDynamicsProcessorParam_HeadRoom, kAudioUnitScope_Global, 0, 6.0, 0)
            AudioUnitSetParameter(dynamicsNode.audioUnit, kDynamicsProcessorParam_AttackTime, kAudioUnitScope_Global, 0, 0.005, 0)
            AudioUnitSetParameter(dynamicsNode.audioUnit, kDynamicsProcessorParam_ReleaseTime, kAudioUnitScope_Global, 0, 0.12, 0)
            AudioUnitSetParameter(dynamicsNode.audioUnit, kDynamicsProcessorParam_OverallGain, kAudioUnitScope_Global, 0, 4.5, 0)

        case .cinemaBass:
            eqNode.bypass = false
            low.gain = 4.5
            mid.gain = 0.0
            high.gain = 1.5
            dynamicsNode.bypass = true

        case .dialogueBoost:
            eqNode.bypass = false
            low.gain = -2.5
            mid.gain = 4.0
            high.gain = 1.0
            dynamicsNode.bypass = true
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
