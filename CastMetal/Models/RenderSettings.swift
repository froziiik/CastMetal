import Foundation

enum RGBRange: String, Codable, CaseIterable, Identifiable, Sendable {
    case full = "Full (0–255)"
    case limited = "Limited (16–235)"

    var id: String { rawValue }
}

enum RefreshRateLock: Int, Codable, CaseIterable, Identifiable, Sendable {
    case auto = 0
    case hz60 = 60
    case hz90 = 90
    case hz120 = 120

    var id: Int { rawValue }

    var label: String {
        switch self {
        case .auto: return "Auto"
        case .hz60: return "60 Hz"
        case .hz90: return "90 Hz"
        case .hz120: return "120 Hz"
        }
    }

    var frameIntervalSeconds: Double? {
        guard rawValue > 0 else { return nil }
        return 1.0 / Double(rawValue)
    }
}

enum FrameGenBackend: String, Codable, CaseIterable, Identifiable, Sendable {
    case metalWarp = "Metal Optical Flow"
    case metalFX = "MetalFX (macOS 26+)"

    var id: String { rawValue }
}

enum AspectMode: String, Codable, CaseIterable, Identifiable, Sendable {
    case fit = "16:9 Fit"
    case fillBelowNotch = "Fill Below Notch"
    case fullFill = "Full Fill"

    var id: String { rawValue }
}

enum AudioEQPreset: String, Codable, CaseIterable, Identifiable, Sendable {
    case flat = "Flat (Reference)"
    case nightMode = "Night Mode"
    case cinemaBass = "Cinema Bass"
    case dialogueBoost = "Dialogue Clarity"

    var id: String { rawValue }
}

/// Complete, Codable rendering and audio sync configuration shared by
/// the Metal pipeline, audio engine, UI controls, and per-game profiles.
struct RenderSettings: Codable, Equatable, Sendable {
    // Color, Range & XDR Tone Mapping
    var rgbRange: RGBRange = .full
    var contrast: Float = 1.0          // 0.5 ... 1.5
    var vibrance: Float = 0.0          // -0.5 ... 0.8
    var brightnessBoost: Float = 1.0   // 0.8 ... 1.6
    var edrEnabled: Bool = false
    var xdrHighlightBoost: Float = 0.0 // 0.0 ... 1.5 (perceptual inverse tone mapping into EDR headroom)

    // Upscaling, Sharpening & De-Banding
    var metalFXUpscalingEnabled: Bool = true
    var sharpening: Float = 0.2        // 0.0 ... 1.0 (Contrast-Adaptive Sharpening)
    var debandingEnabled: Bool = true  // Smooths 8-bit sky / dark gradient banding
    var aspectMode: AspectMode = .fit

    // Retro CRT Post-Processing
    var crtEnabled: Bool = false
    var scanlineIntensity: Float = 0.35 // 0.0 ... 1.0
    var apertureGrille: Float = 0.2     // 0.0 ... 1.0
    var screenCurvature: Float = 0.08   // 0.0 ... 0.25

    // Frame Generation & Protection
    var frameGenEnabled: Bool = false
    var staticSceneThreshold: Float = 0.0025
    var targetRefreshRate: RefreshRateLock = .auto
    var frameGenBackend: FrameGenBackend = .metalWarp
    var hudProtectionEnabled: Bool = true
    var protectBottomLeftHUD: Bool = true
    var protectTopRightHUD: Bool = true
    var cutsceneAutoPauseEnabled: Bool = true

    // Audio Sync & Headphone Processing
    var audioDelayMs: Double = 0.0     // 0 ... 250 ms
    var audioEQPreset: AudioEQPreset = .flat

    // Replay Export
    var discordCompactReplay: Bool = false // Target < 10 MB for Discord without Nitro

    init() {}

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        rgbRange = try c.decodeIfPresent(RGBRange.self, forKey: .rgbRange) ?? .full
        contrast = try c.decodeIfPresent(Float.self, forKey: .contrast) ?? 1.0
        vibrance = try c.decodeIfPresent(Float.self, forKey: .vibrance) ?? 0.0
        brightnessBoost = try c.decodeIfPresent(Float.self, forKey: .brightnessBoost) ?? 1.0
        edrEnabled = try c.decodeIfPresent(Bool.self, forKey: .edrEnabled) ?? false
        xdrHighlightBoost = try c.decodeIfPresent(Float.self, forKey: .xdrHighlightBoost) ?? 0.0
        metalFXUpscalingEnabled = try c.decodeIfPresent(Bool.self, forKey: .metalFXUpscalingEnabled) ?? true
        sharpening = try c.decodeIfPresent(Float.self, forKey: .sharpening) ?? 0.2
        debandingEnabled = try c.decodeIfPresent(Bool.self, forKey: .debandingEnabled) ?? true
        aspectMode = try c.decodeIfPresent(AspectMode.self, forKey: .aspectMode) ?? .fit
        crtEnabled = try c.decodeIfPresent(Bool.self, forKey: .crtEnabled) ?? false
        scanlineIntensity = try c.decodeIfPresent(Float.self, forKey: .scanlineIntensity) ?? 0.35
        apertureGrille = try c.decodeIfPresent(Float.self, forKey: .apertureGrille) ?? 0.2
        screenCurvature = try c.decodeIfPresent(Float.self, forKey: .screenCurvature) ?? 0.08
        frameGenEnabled = try c.decodeIfPresent(Bool.self, forKey: .frameGenEnabled) ?? false
        staticSceneThreshold = try c.decodeIfPresent(Float.self, forKey: .staticSceneThreshold) ?? 0.0025
        targetRefreshRate = try c.decodeIfPresent(RefreshRateLock.self, forKey: .targetRefreshRate) ?? .auto
        frameGenBackend = try c.decodeIfPresent(FrameGenBackend.self, forKey: .frameGenBackend) ?? .metalWarp
        hudProtectionEnabled = try c.decodeIfPresent(Bool.self, forKey: .hudProtectionEnabled) ?? true
        protectBottomLeftHUD = try c.decodeIfPresent(Bool.self, forKey: .protectBottomLeftHUD) ?? true
        protectTopRightHUD = try c.decodeIfPresent(Bool.self, forKey: .protectTopRightHUD) ?? true
        cutsceneAutoPauseEnabled = try c.decodeIfPresent(Bool.self, forKey: .cutsceneAutoPauseEnabled) ?? true
        audioDelayMs = try c.decodeIfPresent(Double.self, forKey: .audioDelayMs) ?? 0.0
        audioEQPreset = try c.decodeIfPresent(AudioEQPreset.self, forKey: .audioEQPreset) ?? .flat
        discordCompactReplay = try c.decodeIfPresent(Bool.self, forKey: .discordCompactReplay) ?? false
    }
}

struct GameProfile: Codable, Identifiable, Equatable, Sendable {
    let id: UUID
    var name: String
    var settings: RenderSettings
    var isBuiltIn: Bool

    init(id: UUID = UUID(), name: String, settings: RenderSettings, isBuiltIn: Bool = false) {
        self.id = id
        self.name = name
        self.settings = settings
        self.isBuiltIn = isBuiltIn
    }
}

enum HUDCorner: String, Codable, CaseIterable, Identifiable, Sendable {
    case topLeft = "Top Left"
    case topRight = "Top Right"
    case bottomLeft = "Bottom Left"
    case bottomRight = "Bottom Right"

    var id: String { rawValue }
}

/// User-customizable visibility toggles for the corner FPS & telemetry HUD.
struct HUDSettings: Codable, Equatable, Sendable {
    var isVisible: Bool = false
    var showFPS: Bool = true
    var showResolution: Bool = true
    var showLatency: Bool = true
    var showGPUTime: Bool = false
    var showFrameTimeGraph: Bool = true
    var corner: HUDCorner = .topLeft

    private static let storageKey = "com.castmetal.hudSettings.v1"

    static func load(from defaults: UserDefaults = .standard) -> HUDSettings {
        guard let data = defaults.data(forKey: storageKey),
              let decoded = try? JSONDecoder().decode(HUDSettings.self, from: data) else {
            return HUDSettings()
        }
        return decoded
    }

    func save(to defaults: UserDefaults = .standard) {
        if let data = try? JSONEncoder().encode(self) {
            defaults.set(data, forKey: Self.storageKey)
        }
    }
}
