import Foundation
import Observation

@MainActor
@Observable
final class ProfileStore {
    private static let storageKey = "com.castmetal.profiles.v1"
    private static let activeIDKey = "com.castmetal.activeProfileID.v1"

    private let defaults: UserDefaults

    private(set) var profiles: [GameProfile] = []
    var activeProfileID: UUID? {
        didSet {
            if let activeProfileID {
                defaults.set(activeProfileID.uuidString, forKey: Self.activeIDKey)
            } else {
                defaults.removeObject(forKey: Self.activeIDKey)
            }
        }
    }

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        load()
    }

    var activeProfile: GameProfile? {
        profiles.first { $0.id == activeProfileID }
    }

    func selectProfile(_ id: UUID) -> RenderSettings? {
        guard let profile = profiles.first(where: { $0.id == id }) else { return nil }
        activeProfileID = id
        return profile.settings
    }

    func selectProfile(at index: Int) -> RenderSettings? {
        guard profiles.indices.contains(index) else { return nil }
        let profile = profiles[index]
        activeProfileID = profile.id
        return profile.settings
    }

    func saveProfile(name: String, settings: RenderSettings) {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        if let existingIndex = profiles.firstIndex(where: { $0.name.caseInsensitiveCompare(trimmed) == .orderedSame }) {
            profiles[existingIndex].settings = settings
            activeProfileID = profiles[existingIndex].id
        } else {
            let newProfile = GameProfile(name: trimmed, settings: settings, isBuiltIn: false)
            profiles.append(newProfile)
            activeProfileID = newProfile.id
        }
        persist()
    }

    func updateActiveProfile(settings: RenderSettings) {
        guard let activeProfileID,
              let index = profiles.firstIndex(where: { $0.id == activeProfileID }) else {
            return
        }
        profiles[index].settings = settings
        persist()
    }

    func deleteProfile(_ id: UUID) {
        guard let index = profiles.firstIndex(where: { $0.id == id }),
              !profiles[index].isBuiltIn else {
            return
        }
        profiles.remove(at: index)
        if activeProfileID == id {
            activeProfileID = profiles.first?.id
        }
        persist()
    }

    private func load() {
        if let data = defaults.data(forKey: Self.storageKey),
           let decoded = try? JSONDecoder().decode([GameProfile].self, from: data),
           !decoded.isEmpty {
            profiles = decoded
        } else {
            profiles = Self.defaultProfiles()
            persist()
        }

        if let savedID = defaults.string(forKey: Self.activeIDKey),
           let uuid = UUID(uuidString: savedID),
           profiles.contains(where: { $0.id == uuid }) {
            activeProfileID = uuid
        } else {
            activeProfileID = profiles.first?.id
        }
    }

    private func persist() {
        if let data = try? JSONEncoder().encode(profiles) {
            defaults.set(data, forKey: Self.storageKey)
        }
    }

    static func defaultProfiles() -> [GameProfile] {
        var competitive = RenderSettings()
        competitive.rgbRange = .full
        competitive.metalFXUpscalingEnabled = true
        competitive.frameGenEnabled = false
        competitive.crtEnabled = false
        competitive.audioDelayMs = 0

        var story30 = RenderSettings()
        story30.rgbRange = .full
        story30.vibrance = 0.14
        story30.contrast = 1.04
        story30.edrEnabled = true
        story30.xdrHighlightBoost = 0.65
        story30.sharpening = 0.35
        story30.debandingEnabled = true
        story30.metalFXUpscalingEnabled = true
        story30.frameGenEnabled = true
        story30.hudProtectionEnabled = true
        story30.protectBottomLeftHUD = true
        story30.protectTopRightHUD = true
        story30.cutsceneAutoPauseEnabled = true
        story30.targetRefreshRate = .hz60
        story30.audioDelayMs = 16
        story30.audioEQPreset = .cinemaBass

        var retroCRT = RenderSettings()
        retroCRT.rgbRange = .limited
        retroCRT.contrast = 1.08
        retroCRT.vibrance = 0.1
        retroCRT.metalFXUpscalingEnabled = false
        retroCRT.frameGenEnabled = false
        retroCRT.crtEnabled = true
        retroCRT.scanlineIntensity = 0.45
        retroCRT.apertureGrille = 0.25
        retroCRT.screenCurvature = 0.10
        retroCRT.audioDelayMs = 0

        return [
            GameProfile(
                id: UUID(uuidString: "00000000-0000-0000-0000-000000000001")!,
                name: "Competitive FPS",
                settings: competitive,
                isBuiltIn: true
            ),
            GameProfile(
                id: UUID(uuidString: "00000000-0000-0000-0000-000000000002")!,
                name: "30 FPS Story Mode",
                settings: story30,
                isBuiltIn: true
            ),
            GameProfile(
                id: UUID(uuidString: "00000000-0000-0000-0000-000000000003")!,
                name: "Retro CRT",
                settings: retroCRT,
                isBuiltIn: true
            )
        ]
    }
}
