import Foundation
import Observation

struct BlacklistedDevice: Codable, Identifiable, Equatable, Sendable {
    let id: String
    let name: String
}

/// Persists blacklisted video and audio capture sources in `UserDefaults`
/// so unwanted devices (e.g. built-in webcam, Continuity Camera, virtual cams)
/// are hidden from menus and skipped during auto-selection.
@MainActor
@Observable
final class DeviceBlacklistStore {
    private static let videoKey = "com.castmetal.blacklist.video.v1"
    private static let audioKey = "com.castmetal.blacklist.audio.v1"

    private let defaults: UserDefaults

    private(set) var blacklistedVideo: [BlacklistedDevice] = []
    private(set) var blacklistedAudio: [BlacklistedDevice] = []

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        load()
    }

    func isVideoBlacklisted(_ id: String) -> Bool {
        blacklistedVideo.contains { $0.id == id }
    }

    func isAudioBlacklisted(_ id: String) -> Bool {
        blacklistedAudio.contains { $0.id == id }
    }

    func blacklistVideo(id: String, name: String) {
        guard !isVideoBlacklisted(id) else { return }
        blacklistedVideo.append(BlacklistedDevice(id: id, name: name))
        persist()
    }

    func restoreVideo(id: String) {
        blacklistedVideo.removeAll { $0.id == id }
        persist()
    }

    func blacklistAudio(id: String, name: String) {
        guard !isAudioBlacklisted(id) else { return }
        blacklistedAudio.append(BlacklistedDevice(id: id, name: name))
        persist()
    }

    func restoreAudio(id: String) {
        blacklistedAudio.removeAll { $0.id == id }
        persist()
    }

    private func load() {
        if let data = defaults.data(forKey: Self.videoKey),
           let decoded = try? JSONDecoder().decode([BlacklistedDevice].self, from: data) {
            blacklistedVideo = decoded
        }
        if let data = defaults.data(forKey: Self.audioKey),
           let decoded = try? JSONDecoder().decode([BlacklistedDevice].self, from: data) {
            blacklistedAudio = decoded
        }
    }

    private func persist() {
        if let data = try? JSONEncoder().encode(blacklistedVideo) {
            defaults.set(data, forKey: Self.videoKey)
        }
        if let data = try? JSONEncoder().encode(blacklistedAudio) {
            defaults.set(data, forKey: Self.audioKey)
        }
    }
}
