@preconcurrency import AVFoundation
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import os

/// Handles instant lossless PNG screenshots from the rendered Metal texture
/// and a rolling 30-second MP4 replay buffer via segmented `AVAssetWriter` chunks.
final class CaptureRecorder: @unchecked Sendable {
    private let writerQueue = DispatchQueue(label: "com.castmetal.replay.writer", qos: .utility)
    private let segmentDurationSeconds: Double = 5.0
    private let maxSegments: Int = 7 // 30–35 seconds rolling window

    private var isBuffering = false
    private var currentWriter: AVAssetWriter?
    private var videoInput: AVAssetWriterInput?
    private var audioInput: AVAssetWriterInput?
    private var currentSegmentURL: URL?
    private var currentSegmentStart: CMTime?
    private var completedSegments: [URL] = []

    // Full-length direct gameplay recording state
    private var isRecordingFull = false
    private var fullWriter: AVAssetWriter?
    private var fullVideoInput: AVAssetWriterInput?
    private var fullAudioInput: AVAssetWriterInput?
    private var fullRecordingURL: URL?
    private var fullRecordingStartedSession = false

    private let tempDirectory: URL

    init() {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("CastMetalReplayBuffer", isDirectory: true)
        self.tempDirectory = dir
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }

    // MARK: - Lossless Screenshot (PNG)

    static func savePNGScreenshot(from cgImage: CGImage) throws -> URL {
        let picturesDir = FileManager.default.urls(for: .picturesDirectory, in: .userDomainMask).first
            ?? FileManager.default.homeDirectoryForCurrentUser
        let outputDir = picturesDir.appendingPathComponent("CastMetal", isDirectory: true)
        try FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)

        let url = outputDir.appendingPathComponent("CastMetal_\(timestampString()).png")
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw NSError(domain: "CastMetal.Screenshot", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Unable to create PNG image destination."
            ])
        }
        CGImageDestinationAddImage(dest, cgImage, nil)
        guard CGImageDestinationFinalize(dest) else {
            throw NSError(domain: "CastMetal.Screenshot", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "Failed to write PNG screenshot."
            ])
        }
        return url
    }

    // MARK: - Full-Length Gameplay Recording (⇧⌘R)

    func startFullRecording() {
        writerQueue.async { [weak self] in
            guard let self, !self.isRecordingFull else { return }
            self.isRecordingFull = true
            self.fullRecordingStartedSession = false
        }
    }

    func stopFullRecording() async -> URL? {
        await withCheckedContinuation { continuation in
            writerQueue.async { [weak self] in
                guard let self else {
                    continuation.resume(returning: nil)
                    return
                }
                self.isRecordingFull = false
                guard let writer = self.fullWriter, let url = self.fullRecordingURL else {
                    self.resetFullRecordingState()
                    continuation.resume(returning: nil)
                    return
                }
                self.fullVideoInput?.markAsFinished()
                self.fullAudioInput?.markAsFinished()

                let sem = DispatchSemaphore(value: 0)
                writer.finishWriting { sem.signal() }
                sem.wait()

                let finalURL = (writer.status == .completed) ? url : nil
                self.resetFullRecordingState()
                continuation.resume(returning: finalURL)
            }
        }
    }

    // MARK: - 30-Second Rolling Replay Buffer

    func setReplayBufferEnabled(_ enabled: Bool) {
        writerQueue.async { [weak self] in
            guard let self else { return }
            if enabled == self.isBuffering { return }
            self.isBuffering = enabled
            if !enabled {
                self.finishCurrentSegmentSync()
                self.cleanupAllSegments()
            }
        }
    }

    func appendVideo(sampleBuffer: CMSampleBuffer) {
        writerQueue.async { [weak self] in
            guard let self else { return }
            guard let formatDesc = CMSampleBufferGetFormatDescription(sampleBuffer) else { return }
            let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
            guard pts.isValid else { return }

            if self.isBuffering {
                if self.currentWriter == nil {
                    let dims = CMVideoFormatDescriptionGetDimensions(formatDesc)
                    self.startNewSegment(width: Int(dims.width), height: Int(dims.height), startTime: pts)
                } else if let start = self.currentSegmentStart,
                          CMTimeGetSeconds(CMTimeSubtract(pts, start)) >= self.segmentDurationSeconds {
                    self.rotateSegment(formatDesc: formatDesc, nextStartTime: pts)
                }

                if let videoInput = self.videoInput, videoInput.isReadyForMoreMediaData {
                    videoInput.append(sampleBuffer)
                }
            }

            if self.isRecordingFull {
                if self.fullWriter == nil {
                    let dims = CMVideoFormatDescriptionGetDimensions(formatDesc)
                    self.setupFullRecordingWriter(width: Int(dims.width), height: Int(dims.height), startTime: pts)
                }
                if self.fullRecordingStartedSession,
                   let vIn = self.fullVideoInput, vIn.isReadyForMoreMediaData {
                    vIn.append(sampleBuffer)
                }
            }
        }
    }

    func appendAudio(sampleBuffer: CMSampleBuffer) {
        writerQueue.async { [weak self] in
            guard let self else { return }
            if self.isBuffering,
               self.currentWriter?.status == .writing,
               let audioInput = self.audioInput,
               audioInput.isReadyForMoreMediaData {
                audioInput.append(sampleBuffer)
            }
            if self.isRecordingFull,
               self.fullRecordingStartedSession,
               self.fullWriter?.status == .writing,
               let fullAudioInput = self.fullAudioInput,
               fullAudioInput.isReadyForMoreMediaData {
                fullAudioInput.append(sampleBuffer)
            }
        }
    }

    /// Exports the last ~30 seconds of buffered segments into `~/Movies/CastMetal/*.mp4`.
    /// When `discordCompact` is true, re-encodes with a 9.5 MB file-size cap for Discord (< 10 MB).
    func saveReplayClip(discordCompact: Bool = false) async throws -> URL {
        let segmentURLs: [URL] = await withCheckedContinuation { continuation in
            writerQueue.async { [weak self] in
                guard let self else {
                    continuation.resume(returning: [])
                    return
                }
                self.finishCurrentSegmentSync()
                let urls = Array(self.completedSegments.suffix(6))
                continuation.resume(returning: urls)
            }
        }

        guard !segmentURLs.isEmpty else {
            throw NSError(domain: "CastMetal.Replay", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Replay buffer is empty. Enable Replay Buffer and wait a few seconds."
            ])
        }

        let composition = AVMutableComposition()
        guard let compVideo = composition.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid) else {
            throw NSError(domain: "CastMetal.Replay", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "Failed to create composition video track."
            ])
        }
        let compAudio = composition.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid)

        var cursor = CMTime.zero
        for url in segmentURLs {
            let asset = AVURLAsset(url: url)
            let duration = try await asset.load(.duration)
            guard duration.isValid, CMTimeGetSeconds(duration) > 0.05 else { continue }
            let range = CMTimeRange(start: .zero, duration: duration)

            if let vTrack = try await asset.loadTracks(withMediaType: .video).first {
                try compVideo.insertTimeRange(range, of: vTrack, at: cursor)
            }
            if let aTrack = try await asset.loadTracks(withMediaType: .audio).first {
                try? compAudio?.insertTimeRange(range, of: aTrack, at: cursor)
            }
            cursor = CMTimeAdd(cursor, duration)
        }

        let moviesDir = FileManager.default.urls(for: .moviesDirectory, in: .userDomainMask).first
            ?? FileManager.default.homeDirectoryForCurrentUser
        let outputDir = moviesDir.appendingPathComponent("CastMetal", isDirectory: true)
        try FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)

        let prefix = discordCompact ? "CastMetal_Discord_" : "CastMetal_Replay_"
        let outputURL = outputDir.appendingPathComponent("\(prefix)\(Self.timestampString()).mp4")
        let preset = discordCompact ? AVAssetExportPreset1280x720 : AVAssetExportPresetPassthrough
        guard let exporter = AVAssetExportSession(asset: composition, presetName: preset) else {
            throw NSError(domain: "CastMetal.Replay", code: 3, userInfo: [
                NSLocalizedDescriptionKey: "Unable to create MP4 export session."
            ])
        }
        if discordCompact {
            exporter.fileLengthLimit = 9_500_000 // Stay cleanly under Discord's 10 MB limit
            exporter.shouldOptimizeForNetworkUse = true
        }
        try await exporter.export(to: outputURL, as: .mp4)
        return outputURL
    }

    // MARK: - Private Segment Management

    private func startNewSegment(width: Int, height: Int, startTime: CMTime) {
        let url = tempDirectory.appendingPathComponent("seg_\(UUID().uuidString).mov")
        guard let writer = try? AVAssetWriter(outputURL: url, fileType: .mov) else { return }

        let videoSettings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.hevc,
            AVVideoWidthKey: max(16, width),
            AVVideoHeightKey: max(16, height),
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: 16_000_000,
                AVVideoExpectedSourceFrameRateKey: 60
            ]
        ]
        let vInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
        vInput.expectsMediaDataInRealTime = true

        let audioSettings: [String: Any] = [
            AVFormatIDKey: kAudioFormatMPEG4AAC,
            AVSampleRateKey: 48_000,
            AVNumberOfChannelsKey: 2,
            AVEncoderBitRateKey: 192_000
        ]
        let aInput = AVAssetWriterInput(mediaType: .audio, outputSettings: audioSettings)
        aInput.expectsMediaDataInRealTime = true

        if writer.canAdd(vInput) { writer.add(vInput) }
        if writer.canAdd(aInput) { writer.add(aInput) }

        guard writer.startWriting() else { return }
        writer.startSession(atSourceTime: startTime)

        currentWriter = writer
        videoInput = vInput
        audioInput = aInput
        currentSegmentURL = url
        currentSegmentStart = startTime
    }

    private func rotateSegment(formatDesc: CMFormatDescription, nextStartTime: CMTime) {
        finishCurrentSegmentSync()
        let dims = CMVideoFormatDescriptionGetDimensions(formatDesc)
        startNewSegment(width: Int(dims.width), height: Int(dims.height), startTime: nextStartTime)
    }

    private func finishCurrentSegmentSync() {
        guard let writer = currentWriter, let url = currentSegmentURL else { return }
        videoInput?.markAsFinished()
        audioInput?.markAsFinished()

        let semaphore = DispatchSemaphore(value: 0)
        writer.finishWriting {
            semaphore.signal()
        }
        semaphore.wait()

        if writer.status == .completed {
            completedSegments.append(url)
            while completedSegments.count > maxSegments {
                let oldest = completedSegments.removeFirst()
                try? FileManager.default.removeItem(at: oldest)
            }
        } else {
            try? FileManager.default.removeItem(at: url)
        }

        currentWriter = nil
        videoInput = nil
        audioInput = nil
        currentSegmentURL = nil
        currentSegmentStart = nil
    }

    private func cleanupAllSegments() {
        for url in completedSegments {
            try? FileManager.default.removeItem(at: url)
        }
        completedSegments.removeAll()
    }

    private func setupFullRecordingWriter(width: Int, height: Int, startTime: CMTime) {
        let moviesDir = FileManager.default.urls(for: .moviesDirectory, in: .userDomainMask).first
            ?? FileManager.default.homeDirectoryForCurrentUser
        let outputDir = moviesDir.appendingPathComponent("CastMetal", isDirectory: true)
        try? FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)

        let url = outputDir.appendingPathComponent("CastMetal_Recording_\(Self.timestampString()).mp4")
        guard let writer = try? AVAssetWriter(outputURL: url, fileType: .mp4) else { return }

        let videoSettings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.hevc,
            AVVideoWidthKey: max(16, width),
            AVVideoHeightKey: max(16, height),
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: 20_000_000,
                AVVideoExpectedSourceFrameRateKey: 60
            ]
        ]
        let vIn = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
        vIn.expectsMediaDataInRealTime = true

        let audioSettings: [String: Any] = [
            AVFormatIDKey: kAudioFormatMPEG4AAC,
            AVSampleRateKey: 48_000,
            AVNumberOfChannelsKey: 2,
            AVEncoderBitRateKey: 256_000
        ]
        let aIn = AVAssetWriterInput(mediaType: .audio, outputSettings: audioSettings)
        aIn.expectsMediaDataInRealTime = true

        if writer.canAdd(vIn) { writer.add(vIn) }
        if writer.canAdd(aIn) { writer.add(aIn) }

        guard writer.startWriting() else { return }
        writer.startSession(atSourceTime: startTime)

        fullWriter = writer
        fullVideoInput = vIn
        fullAudioInput = aIn
        fullRecordingURL = url
        fullRecordingStartedSession = true
    }

    private func resetFullRecordingState() {
        fullWriter = nil
        fullVideoInput = nil
        fullAudioInput = nil
        fullRecordingURL = nil
        fullRecordingStartedSession = false
    }

    private static func timestampString() -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        return formatter.string(from: Date())
    }
}
