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

/// Complete, Codable rendering and audio sync configuration shared by
/// the Metal pipeline, audio engine, UI controls, and per-game profiles.
struct RenderSettings: Codable, Equatable, Sendable {
    // Color & Range Correction
    var rgbRange: RGBRange = .full
    var contrast: Float = 1.0          // 0.5 ... 1.5
    var vibrance: Float = 0.0          // -0.5 ... 0.8
    var brightnessBoost: Float = 1.0   // 0.8 ... 1.6 (SDR-to-HDR boost)
    var edrEnabled: Bool = false

    // MetalFX Spatial Upscaling
    var metalFXUpscalingEnabled: Bool = true

    // Retro CRT Post-Processing
    var crtEnabled: Bool = false
    var scanlineIntensity: Float = 0.35 // 0.0 ... 1.0
    var apertureGrille: Float = 0.2     // 0.0 ... 1.0
    var screenCurvature: Float = 0.08   // 0.0 ... 0.25

    // Frame Generation
    var frameGenEnabled: Bool = false
    var staticSceneThreshold: Float = 0.0025 // Mean optical-flow magnitude below which interpolation pauses
    var targetRefreshRate: RefreshRateLock = .auto
    var frameGenBackend: FrameGenBackend = .metalWarp

    // Audio Sync
    var audioDelayMs: Double = 0.0     // 0 ... 250 ms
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
