import AppKit
@preconcurrency import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import Observation
import os

struct CaptureDeviceInfo: Identifiable, Hashable, Sendable {
    let id: String
    let name: String
    let manufacturer: String
    let isExternal: Bool
}

enum PermissionStatus: Equatable, Sendable {
    case unknown
    case authorized
    case denied
}

/// Coordinates AVFoundation UVC capture, delayed audio routing, Metal rendering,
/// display-sleep prevention (`IOPMAssertion`), telemetry, profiles, and replay recording.
@MainActor
@Observable
final class CaptureManager {
    private(set) var allVideoDevices: [CaptureDeviceInfo] = []
    private(set) var allAudioDevices: [CaptureDeviceInfo] = []
    private(set) var audioOutputDevices: [AudioOutputDevice] = []

    var videoDevices: [CaptureDeviceInfo] {
        allVideoDevices.filter { !blacklistStore.isVideoBlacklisted($0.id) }
    }

    var audioDevices: [CaptureDeviceInfo] {
        allAudioDevices.filter { !blacklistStore.isAudioBlacklisted($0.id) }
    }

    var selectedVideoDeviceID: String?
    var selectedAudioDeviceID: String?
    var selectedAudioOutputDeviceUID: String? {
        didSet {
            if let uid = selectedAudioOutputDeviceUID {
                UserDefaults.standard.set(uid, forKey: Self.audioOutputUIDKey)
            } else {
                UserDefaults.standard.removeObject(forKey: Self.audioOutputUIDKey)
            }
            audioEngine.setOutputDevice(uid: selectedAudioOutputDeviceUID)
        }
    }

    private static let audioOutputUIDKey = "com.castmetal.audioOutputUID.v1"

    private(set) var isRunning = false
    private(set) var isRecording = false
    private(set) var recordingElapsedSeconds = 0
    private(set) var activeFormatSummary = ""
    private(set) var telemetry = TelemetrySnapshot()
    private(set) var errorMessage: String?
    private(set) var toastMessage: String?
    private(set) var cameraPermission: PermissionStatus = .unknown
    private(set) var microphonePermission: PermissionStatus = .unknown

    var autoLaunchOnUSBConnect = true
    private var isAppFocused = true
    private var isWindowOccluded = false
    private var recordingTimerTask: Task<Void, Never>?

    var replayBufferEnabled = false {
        didSet {
            recorder.setReplayBufferEnabled(replayBufferEnabled)
        }
    }

    var isMuted = false {
        didSet {
            updateEffectiveAudioGain()
        }
    }

    var volume: Float = 1.0 {
        didSet {
            updateEffectiveAudioGain()
        }
    }

    var settings: RenderSettings {
        didSet {
            renderer?.updateSettings(settings)
            audioEngine.delayMs = settings.audioDelayMs
            audioEngine.setEQPreset(settings.audioEQPreset)
            updateEffectiveAudioGain()
            updateEffectiveRenderPause()
        }
    }

    let profileStore: ProfileStore
    let blacklistStore: DeviceBlacklistStore
    let renderer: MetalVideoRenderer?
    private let audioEngine: DelayedAudioEngine
    private let recorder: CaptureRecorder
    private let powerAssertion = PowerAssertionManager()
    private let pipeline: CapturePipeline
    private var notificationTasks: [Task<Void, Never>] = []
    private var toastClearTask: Task<Void, Never>?

    var onExternalCaptureConnected: (() -> Void)?

    init(
        profileStore: ProfileStore = ProfileStore(),
        blacklistStore: DeviceBlacklistStore = DeviceBlacklistStore()
    ) {
        self.profileStore = profileStore
        self.blacklistStore = blacklistStore
        let initialSettings = profileStore.activeProfile?.settings ?? RenderSettings()
        self.settings = initialSettings

        let renderer = MetalVideoRenderer()
        self.renderer = renderer
        self.audioEngine = DelayedAudioEngine()
        self.recorder = CaptureRecorder()
        self.pipeline = CapturePipeline(
            renderer: renderer,
            audioEngine: audioEngine,
            recorder: recorder
        )

        renderer?.updateSettings(initialSettings)
        audioEngine.delayMs = initialSettings.audioDelayMs
        audioEngine.setEQPreset(initialSettings.audioEQPreset)
        audioEngine.gain = 1.0

        let savedOutputUID = UserDefaults.standard.string(forKey: Self.audioOutputUIDKey)
        self.selectedAudioOutputDeviceUID = savedOutputUID
        audioEngine.setOutputDevice(uid: savedOutputUID)
        self.audioOutputDevices = AudioOutputDeviceDiscovery.listOutputDevices()

        renderer?.onTelemetryUpdate = { [weak self] snapshot in
            Task { @MainActor [weak self] in
                self?.telemetry = snapshot
            }
        }

        pipeline.onSessionStateChange = { [weak self] running, summary, error in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isRunning = running
                self.activeFormatSummary = summary
                self.errorMessage = error
                self.powerAssertion.setPreventDisplaySleep(running)
                if !running {
                    self.telemetry = TelemetrySnapshot()
                }
            }
        }
    }

    func start() async {
        await requestPermissions()
        refreshDevices(autoSelect: true)
        observeDeviceNotifications()

        if cameraPermission == .authorized, selectedVideoDeviceID != nil {
            reconfigureSession()
        }
    }

    func stop() {
        for task in notificationTasks {
            task.cancel()
        }
        notificationTasks.removeAll()
        powerAssertion.setPreventDisplaySleep(false)
        recorder.setReplayBufferEnabled(false)
        pipeline.stop()
    }

    func selectVideoDevice(_ id: String?) {
        guard selectedVideoDeviceID != id else { return }
        selectedVideoDeviceID = id
        if let id, let matchedAudio = matchAudioDevice(forVideoID: id) {
            selectedAudioDeviceID = matchedAudio
        }
        reconfigureSession()
    }

    func selectAudioDevice(_ id: String?) {
        guard selectedAudioDeviceID != id else { return }
        selectedAudioDeviceID = id
        reconfigureSession()
    }

    func blacklistVideoDevice(_ device: CaptureDeviceInfo) {
        blacklistStore.blacklistVideo(id: device.id, name: device.name)
        if selectedVideoDeviceID == device.id {
            selectedVideoDeviceID = nil
            refreshDevices(autoSelect: true)
            reconfigureSession()
        }
        showToast("Blacklisted \(device.name)")
    }

    func restoreVideoDevice(_ id: String) {
        blacklistStore.restoreVideo(id: id)
        let hadSelection = (selectedVideoDeviceID != nil)
        refreshDevices(autoSelect: !hadSelection)
        if !hadSelection, selectedVideoDeviceID != nil {
            reconfigureSession()
        }
    }

    func blacklistAudioDevice(_ device: CaptureDeviceInfo) {
        blacklistStore.blacklistAudio(id: device.id, name: device.name)
        if selectedAudioDeviceID == device.id {
            selectedAudioDeviceID = selectedVideoDeviceID.flatMap { matchAudioDevice(forVideoID: $0) }
            reconfigureSession()
        }
        showToast("Blacklisted \(device.name)")
    }

    func restoreAudioDevice(_ id: String) {
        blacklistStore.restoreAudio(id: id)
        refreshDevices(autoSelect: false)
    }

    func toggleFrameGeneration() {
        settings.frameGenEnabled.toggle()
        showToast(settings.frameGenEnabled ? "Frame Generation On (2x)" : "Frame Generation Off")
    }

    func toggleSplitScreenComparison() {
        settings.splitScreenComparison.toggle()
        showToast(settings.splitScreenComparison ? "Before / After Split-Screen On" : "Split-Screen Off")
    }

    func toggleRecording() {
        if isRecording {
            isRecording = false
            recordingTimerTask?.cancel()
            recordingTimerTask = nil
            showToast("Stopping recording…")
            Task {
                if let url = await recorder.stopFullRecording() {
                    showToast("Saved \(url.lastPathComponent)")
                } else {
                    showToast("Recording stopped")
                }
                recordingElapsedSeconds = 0
            }
        } else {
            guard isRunning else {
                showToast("Start a capture signal before recording")
                return
            }
            recorder.startFullRecording()
            isRecording = true
            recordingElapsedSeconds = 0
            showToast("Recording started")
            recordingTimerTask?.cancel()
            recordingTimerTask = Task { @MainActor [weak self] in
                while !Task.isCancelled {
                    try? await Task.sleep(for: .seconds(1))
                    guard !Task.isCancelled, let self, self.isRecording else { break }
                    self.recordingElapsedSeconds += 1
                }
            }
        }
    }

    func sampleAudioMeterLevels() -> (left: Float, right: Float) {
        audioEngine.ringBuffer.sampleMeterLevels()
    }

    func setAppFocused(_ focused: Bool) {
        isAppFocused = focused
        updateEffectiveAudioGain()
    }

    func setWindowOccludedOrMinimized(_ occluded: Bool) {
        isWindowOccluded = occluded
        updateEffectiveRenderPause()
    }

    private func updateEffectiveAudioGain() {
        let shouldMute = isMuted || (settings.muteWhenUnfocused && !isAppFocused)
        audioEngine.gain = shouldMute ? 0 : volume
    }

    private func updateEffectiveRenderPause() {
        renderer?.setRenderingPaused(settings.pauseWhenMinimized && isWindowOccluded)
    }

    func applyProfile(_ id: UUID) {
        if let profileSettings = profileStore.selectProfile(id) {
            settings = profileSettings
            if let name = profileStore.activeProfile?.name {
                showToast("Profile: \(name)")
            }
        }
    }

    func applyProfile(at index: Int) {
        if let profileSettings = profileStore.selectProfile(at: index) {
            settings = profileSettings
            if let name = profileStore.activeProfile?.name {
                showToast("Profile: \(name)")
            }
        }
    }

    func saveCurrentAsProfile(name: String) {
        profileStore.saveProfile(name: name, settings: settings)
        showToast("Saved Profile: \(name)")
    }

    func captureScreenshot() {
        guard let cgImage = renderer?.captureLatestCGImage() else {
            showToast("No active frame to capture")
            return
        }
        do {
            let url = try CaptureRecorder.savePNGScreenshot(from: cgImage)
            showToast("Saved \(url.lastPathComponent)")
        } catch {
            showToast("Screenshot failed: \(error.localizedDescription)")
        }
    }

    func copyScreenshotToClipboard() {
        guard let cgImage = renderer?.captureLatestCGImage() else {
            showToast("No active frame to copy")
            return
        }
        let image = NSImage(cgImage: cgImage, size: NSSize(width: cgImage.width, height: cgImage.height))
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.writeObjects([image])
        showToast("Screenshot copied to clipboard")
    }

    func saveReplayClip(discordCompact: Bool? = nil) {
        if !replayBufferEnabled {
            replayBufferEnabled = true
            showToast("Replay Buffer enabled — press ⌘R again once buffered")
            return
        }
        let compact = discordCompact ?? settings.discordCompactReplay
        showToast(compact ? "Exporting Discord (<10 MB) replay…" : "Saving 30s replay…")
        Task {
            do {
                let url = try await recorder.saveReplayClip(discordCompact: compact)
                showToast("Saved \(url.lastPathComponent)")
            } catch {
                showToast(error.localizedDescription)
            }
        }
    }

    func showToast(_ message: String) {
        toastMessage = message
        toastClearTask?.cancel()
        toastClearTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: .seconds(2.5))
            guard !Task.isCancelled else { return }
            self?.toastMessage = nil
        }
    }

    func refreshAudioOutputDevices() {
        audioOutputDevices = AudioOutputDeviceDiscovery.listOutputDevices()
    }

    func refreshDevices(autoSelect: Bool = false) {
        refreshAudioOutputDevices()
        let videoDiscovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.external, .builtInWideAngleCamera],
            mediaType: .video,
            position: .unspecified
        )
        let discoveredVideos = videoDiscovery.devices
            .map { device in
                CaptureDeviceInfo(
                    id: device.uniqueID,
                    name: device.localizedName,
                    manufacturer: device.manufacturer,
                    isExternal: device.deviceType == .external
                )
            }
            .sorted { lhs, rhs in
                if lhs.isExternal != rhs.isExternal { return lhs.isExternal }
                return lhs.name.localizedStandardCompare(rhs.name) == .orderedAscending
            }

        let audioDiscovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.external, .microphone],
            mediaType: .audio,
            position: .unspecified
        )
        let discoveredAudios = audioDiscovery.devices
            .map { device in
                CaptureDeviceInfo(
                    id: device.uniqueID,
                    name: device.localizedName,
                    manufacturer: device.manufacturer,
                    isExternal: device.deviceType == .external
                )
            }
            .sorted { lhs, rhs in
                if lhs.isExternal != rhs.isExternal { return lhs.isExternal }
                return lhs.name.localizedStandardCompare(rhs.name) == .orderedAscending
            }

        allVideoDevices = discoveredVideos
        allAudioDevices = discoveredAudios

        let availableVideos = videoDevices
        let availableAudios = audioDevices

        if let currentVideo = selectedVideoDeviceID,
           !availableVideos.contains(where: { $0.id == currentVideo }) {
            selectedVideoDeviceID = nil
        }
        if let currentAudio = selectedAudioDeviceID,
           !availableAudios.contains(where: { $0.id == currentAudio }) {
            selectedAudioDeviceID = nil
        }

        if autoSelect || selectedVideoDeviceID == nil {
            if let externalVideo = availableVideos.first(where: { $0.isExternal }) {
                selectedVideoDeviceID = externalVideo.id
            } else if autoSelect, let firstVideo = availableVideos.first {
                selectedVideoDeviceID = firstVideo.id
            }
        }

        if selectedAudioDeviceID == nil, let videoID = selectedVideoDeviceID {
            selectedAudioDeviceID = matchAudioDevice(forVideoID: videoID)
        }
    }

    func reconfigureSession() {
        guard cameraPermission == .authorized else { return }
        let videoID = selectedVideoDeviceID
        let isBuiltInCamera = videoID.flatMap { id in
            allVideoDevices.first(where: { $0.id == id }).map { !$0.isExternal }
        } ?? false
        renderer?.setSourceIsBuiltInCamera(isBuiltInCamera)
        let audioID = (microphonePermission == .authorized) ? selectedAudioDeviceID : nil
        pipeline.configureAndStart(videoDeviceID: videoID, audioDeviceID: audioID)
    }

    private func requestPermissions() async {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            cameraPermission = .authorized
        case .notDetermined:
            let granted = await AVCaptureDevice.requestAccess(for: .video)
            cameraPermission = granted ? .authorized : .denied
        default:
            cameraPermission = .denied
        }

        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            microphonePermission = .authorized
        case .notDetermined:
            let granted = await AVCaptureDevice.requestAccess(for: .audio)
            microphonePermission = granted ? .authorized : .denied
        default:
            microphonePermission = .denied
        }
    }

    private func observeDeviceNotifications() {
        guard notificationTasks.isEmpty else { return }

        let connectedTask = Task { [weak self] in
            for await _ in NotificationCenter.default.notifications(named: AVCaptureDevice.wasConnectedNotification) {
                guard let self else { break }
                let previousVideo = self.selectedVideoDeviceID
                let previousAudio = self.selectedAudioDeviceID
                self.refreshDevices(autoSelect: previousVideo == nil)

                if let external = self.videoDevices.first(where: { $0.isExternal }) {
                    if self.videoDevices.first(where: { $0.id == self.selectedVideoDeviceID })?.isExternal != true {
                        self.selectedVideoDeviceID = external.id
                        self.selectedAudioDeviceID = self.matchAudioDevice(forVideoID: external.id)
                    }
                    if self.autoLaunchOnUSBConnect {
                        self.onExternalCaptureConnected?()
                    }
                }
                if self.selectedVideoDeviceID != previousVideo || self.selectedAudioDeviceID != previousAudio {
                    self.reconfigureSession()
                }
            }
        }

        let disconnectedTask = Task { [weak self] in
            for await _ in NotificationCenter.default.notifications(named: AVCaptureDevice.wasDisconnectedNotification) {
                guard let self else { break }
                let previousVideo = self.selectedVideoDeviceID
                let previousAudio = self.selectedAudioDeviceID
                self.refreshDevices(autoSelect: false)
                if self.selectedVideoDeviceID != previousVideo || self.selectedAudioDeviceID != previousAudio {
                    self.reconfigureSession()
                }
            }
        }

        notificationTasks = [connectedTask, disconnectedTask]
    }

    private func matchAudioDevice(forVideoID videoID: String) -> String? {
        guard let video = videoDevices.first(where: { $0.id == videoID }) else { return nil }
        guard video.isExternal else { return nil }

        let externalAudios = audioDevices.filter(\.isExternal)
        if let exactMatch = externalAudios.first(where: {
            $0.name.localizedCaseInsensitiveContains(video.name) ||
            video.name.localizedCaseInsensitiveContains($0.name)
        }) {
            return exactMatch.id
        }
        if !video.manufacturer.isEmpty,
           let manufacturerMatch = externalAudios.first(where: {
               $0.manufacturer.caseInsensitiveCompare(video.manufacturer) == .orderedSame
           }) {
            return manufacturerMatch.id
        }
        return externalAudios.first?.id
    }
}

// MARK: - Low-Latency Capture Pipeline

private final class CapturePipeline: NSObject,
    AVCaptureVideoDataOutputSampleBufferDelegate,
    AVCaptureAudioDataOutputSampleBufferDelegate,
    @unchecked Sendable {

    private let renderer: MetalVideoRenderer?
    private let audioEngine: DelayedAudioEngine
    private let recorder: CaptureRecorder

    private let session = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "com.castmetal.capture.session", qos: .userInitiated)
    private let videoOutputQueue = DispatchQueue(label: "com.castmetal.capture.video", qos: .userInteractive)
    private let audioOutputQueue = DispatchQueue(label: "com.castmetal.capture.audio", qos: .userInteractive)

    private let videoOutput = AVCaptureVideoDataOutput()
    private let audioOutput = AVCaptureAudioDataOutput()

    var onSessionStateChange: (@Sendable (Bool, String, String?) -> Void)?

    init(
        renderer: MetalVideoRenderer?,
        audioEngine: DelayedAudioEngine,
        recorder: CaptureRecorder
    ) {
        self.renderer = renderer
        self.audioEngine = audioEngine
        self.recorder = recorder
        super.init()

        videoOutput.alwaysDiscardsLateVideoFrames = true
        videoOutput.setSampleBufferDelegate(self, queue: videoOutputQueue)

        audioOutput.audioSettings = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: 48_000,
            AVNumberOfChannelsKey: 2,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsNonInterleaved: true
        ]
        audioOutput.setSampleBufferDelegate(self, queue: audioOutputQueue)
    }

    func stop() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            if self.session.isRunning {
                self.session.stopRunning()
            }
            self.audioEngine.stop()
            self.renderer?.clear()
            self.onSessionStateChange?(false, "", nil)
        }
    }

    func configureAndStart(videoDeviceID: String?, audioDeviceID: String?) {
        sessionQueue.async { [weak self] in
            guard let self else { return }

            guard let videoDeviceID,
                  let videoDevice = AVCaptureDevice(uniqueID: videoDeviceID) else {
                if self.session.isRunning {
                    self.session.stopRunning()
                }
                self.audioEngine.stop()
                self.renderer?.clear()
                self.onSessionStateChange?(false, "", nil)
                return
            }

            self.session.beginConfiguration()

            for input in self.session.inputs {
                self.session.removeInput(input)
            }
            for output in self.session.outputs {
                self.session.removeOutput(output)
            }

            let videoInput: AVCaptureDeviceInput
            do {
                videoInput = try AVCaptureDeviceInput(device: videoDevice)
            } catch {
                self.session.commitConfiguration()
                self.onSessionStateChange?(false, "", "Unable to open video device: \(error.localizedDescription)")
                return
            }

            guard self.session.canAddInput(videoInput) else {
                self.session.commitConfiguration()
                self.onSessionStateChange?(false, "", "Cannot add video input to capture session.")
                return
            }
            self.session.addInput(videoInput)

            let chosen = Self.selectBestFormat(for: videoDevice)
            var formatSummary = ""
            var preferredPixelFormat: OSType = kCVPixelFormatType_32BGRA

            if let chosen {
                do {
                    try videoDevice.lockForConfiguration()
                    videoDevice.activeFormat = chosen.format
                    videoDevice.activeVideoMinFrameDuration = chosen.frameRateRange.minFrameDuration
                    videoDevice.activeVideoMaxFrameDuration = chosen.frameRateRange.minFrameDuration
                    videoDevice.unlockForConfiguration()

                    let dims = CMVideoFormatDescriptionGetDimensions(chosen.format.formatDescription)
                    let fps = Int(chosen.frameRateRange.maxFrameRate.rounded())
                    formatSummary = "\(dims.width)×\(dims.height) · \(fps) fps"

                    let subType = CMFormatDescriptionGetMediaSubType(chosen.format.formatDescription)
                    if subType == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ||
                       subType == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange {
                        preferredPixelFormat = subType
                    }
                } catch {
                    // Fall back to device default format
                }
            }

            self.videoOutput.alwaysDiscardsLateVideoFrames = true
            self.videoOutput.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: preferredPixelFormat,
                kCVPixelBufferMetalCompatibilityKey as String: true
            ]

            guard self.session.canAddOutput(self.videoOutput) else {
                self.session.commitConfiguration()
                self.onSessionStateChange?(false, "", "Cannot add video output to capture session.")
                return
            }
            self.session.addOutput(self.videoOutput)

            var hasAudio = false
            if let audioDeviceID,
               let audioDevice = AVCaptureDevice(uniqueID: audioDeviceID),
               let audioInput = try? AVCaptureDeviceInput(device: audioDevice),
               self.session.canAddInput(audioInput) {
                self.session.addInput(audioInput)
                if self.session.canAddOutput(self.audioOutput) {
                    self.session.addOutput(self.audioOutput)
                    hasAudio = true
                }
            }

            self.session.commitConfiguration()

            if let chosen {
                do {
                    try videoDevice.lockForConfiguration()
                    videoDevice.activeVideoMinFrameDuration = chosen.frameRateRange.minFrameDuration
                    videoDevice.activeVideoMaxFrameDuration = chosen.frameRateRange.minFrameDuration
                    videoDevice.unlockForConfiguration()
                } catch {
                    // Non-fatal
                }
            }

            if hasAudio {
                self.audioEngine.start()
            } else {
                self.audioEngine.stop()
            }

            if !self.session.isRunning {
                self.session.startRunning()
            }

            self.onSessionStateChange?(self.session.isRunning, formatSummary, nil)
        }
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        if output === videoOutput {
            guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
            renderer?.render(pixelBuffer: pixelBuffer)
            recorder.appendVideo(sampleBuffer: sampleBuffer)
        } else if output === audioOutput {
            audioEngine.enqueue(sampleBuffer: sampleBuffer)
            recorder.appendAudio(sampleBuffer: sampleBuffer)
        }
    }

    // MARK: - Format Selection

    private struct FormatCandidate {
        let format: AVCaptureDevice.Format
        let frameRateRange: AVFrameRateRange
        let pixels: Int64
        let maxFPS: Double
        let pixelFormatPriority: Int
    }

    private static func selectBestFormat(for device: AVCaptureDevice) -> FormatCandidate? {
        var candidates: [FormatCandidate] = []
        for format in device.formats {
            let dims = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            let pixels = Int64(dims.width) * Int64(dims.height)
            guard pixels > 0 else { continue }

            guard let bestRange = format.videoSupportedFrameRateRanges.max(by: { $0.maxFrameRate < $1.maxFrameRate }) else {
                continue
            }

            let subType = CMFormatDescriptionGetMediaSubType(format.formatDescription)
            let priority: Int
            switch subType {
            case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                 kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:
                priority = 4
            case kCVPixelFormatType_32BGRA:
                priority = 3
            case kCVPixelFormatType_422YpCbCr8,
                 kCVPixelFormatType_422YpCbCr8_yuvs:
                priority = 2
            default:
                priority = 1
            }

            candidates.append(
                FormatCandidate(
                    format: format,
                    frameRateRange: bestRange,
                    pixels: pixels,
                    maxFPS: bestRange.maxFrameRate,
                    pixelFormatPriority: priority
                )
            )
        }

        guard !candidates.isEmpty else { return nil }
        let hasHighFrameRate = candidates.contains { $0.maxFPS >= 59.5 }
        let pool = hasHighFrameRate ? candidates.filter { $0.maxFPS >= 59.5 } : candidates

        return pool.max { lhs, rhs in
            if lhs.pixels != rhs.pixels { return lhs.pixels < rhs.pixels }
            if abs(lhs.maxFPS - rhs.maxFPS) > 0.5 { return lhs.maxFPS < rhs.maxFPS }
            return lhs.pixelFormatPriority < rhs.pixelFormatPriority
        }
    }
}
