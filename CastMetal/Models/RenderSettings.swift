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
    case hz144 = 144
    case hz160 = 160
    case hz165 = 165
    case hz180 = 180
    case hz240 = 240
    case hz360 = 360

    var id: Int { rawValue }

    var label: String {
        self == .auto ? "Auto" : "\(rawValue) Hz"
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

enum FrameGenTarget: String, Codable, CaseIterable, Identifiable, Sendable {
    case double = "2×"
    case triple = "3×"
    case quadruple = "4×"
    case adaptive = "Adaptive"

    var id: String { rawValue }

    func outputRate(inputRate: Double, displayRate: Double, refreshLock: RefreshRateLock) -> Double {
        let requestedRate: Double
        switch self {
        case .double: requestedRate = inputRate * 2
        case .triple: requestedRate = inputRate * 3
        case .quadruple: requestedRate = inputRate * 4
        case .adaptive: requestedRate = displayRate
        }
        let cap = refreshLock == .auto ? 360 : Double(refreshLock.rawValue)
        return min(requestedRate, displayRate, cap)
    }
}

enum AspectMode: String, Codable, CaseIterable, Identifiable, Sendable {
    case fit = "16:9 Fit"
    case fillBelowNotch = "Fill Below Notch"
    case fullFill = "Full Fill"

    var id: String { rawValue }
}

enum RotationAngle: Int, Codable, CaseIterable, Identifiable, Sendable {
    case deg0 = 0
    case deg90 = 90
    case deg180 = 180
    case deg270 = 270

    var id: Int { rawValue }

    var label: String {
        switch self {
        case .deg0: return "0° (Normal)"
        case .deg90: return "90° (TATE CW)"
        case .deg180: return "180° (Flipped)"
        case .deg270: return "270° (TATE CCW)"
        }
    }

    var swapsDimensions: Bool {
        self == .deg90 || self == .deg270
    }
}

enum AudioEQPreset: String, Codable, CaseIterable, Identifiable, Sendable {
    case flat = "Flat (Reference)"
    case nightMode = "Night Mode"
    case cinemaBass = "Cinema Bass"
    case dialogueBoost = "Dialogue Clarity"

    var id: String { rawValue }
}

enum MirrorMode: String, Codable, CaseIterable, Identifiable, Sendable {
    case auto = "Auto (Cameras Only)"
    case on = "Always Mirror"
    case off = "Off"

    var id: String { rawValue }
}

/// Complete, Codable rendering and audio sync configuration shared by
/// the Metal pipeline, audio engine, UI controls, and per-game profiles.
struct RenderSettings: Codable, Equatable, Sendable {
    // Color, Range, LUT & XDR Tone Mapping
    var rgbRange: RGBRange = .full
    var contrast: Float = 1.0          // 0.5 ... 1.5
    var vibrance: Float = 0.0          // -0.5 ... 0.8
    var brightnessBoost: Float = 1.0   // 0.8 ... 1.6
    var edrEnabled: Bool = false
    var xdrHighlightBoost: Float = 0.0 // 0.0 ... 1.5
    var lutPath: String? = nil         // Path to .cube 3D LUT file
    var lutIntensity: Float = 1.0      // 0.0 ... 1.0

    // Upscaling, Sharpening, De-Banding & Framing
    var metalFXUpscalingEnabled: Bool = true
    var sharpening: Float = 0.2        // 0.0 ... 1.0
    var debandingEnabled: Bool = true
    var aspectMode: AspectMode = .fit
    var overscanCrop: Float = 0.0      // 0.0 ... 0.15
    var customZoom: Float = 1.0        // 1.0 ... 2.0
    var rotation: RotationAngle = .deg0
    var mirrorMode: MirrorMode = .auto

    // Before / After Live Comparison (⌘\)
    var splitScreenComparison: Bool = false
    var splitScreenPosition: Float = 0.5 // 0.05 ... 0.95

    // Retro CRT Post-Processing
    var crtEnabled: Bool = false
    var scanlineIntensity: Float = 0.35
    var apertureGrille: Float = 0.2
    var screenCurvature: Float = 0.08

    // Frame Generation & Protection
    var frameGenEnabled: Bool = false
    var staticSceneThreshold: Float = 0.0003
    var targetRefreshRate: RefreshRateLock = .auto
    var frameGenBackend: FrameGenBackend = .metalWarp
    var frameGenTarget: FrameGenTarget = .double
    var usesDisplayPacedFrameGen: Bool { frameGenEnabled && frameGenBackend == .metalWarp }
    var hudProtectionEnabled: Bool = true
    var protectBottomLeftHUD: Bool = true
    var protectTopRightHUD: Bool = true
    var cutsceneAutoPauseEnabled: Bool = true

    // Audio Sync & Multitasking
    var audioDelayMs: Double = 0.0     // 0 ... 250 ms
    var audioEQPreset: AudioEQPreset = .flat
    var muteWhenUnfocused: Bool = false
    var pauseWhenMinimized: Bool = true

    // Replay Export
    var discordCompactReplay: Bool = false

    init() {}

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        rgbRange = try c.decodeIfPresent(RGBRange.self, forKey: .rgbRange) ?? .full
        contrast = try c.decodeIfPresent(Float.self, forKey: .contrast) ?? 1.0
        vibrance = try c.decodeIfPresent(Float.self, forKey: .vibrance) ?? 0.0
        brightnessBoost = try c.decodeIfPresent(Float.self, forKey: .brightnessBoost) ?? 1.0
        edrEnabled = try c.decodeIfPresent(Bool.self, forKey: .edrEnabled) ?? false
        xdrHighlightBoost = try c.decodeIfPresent(Float.self, forKey: .xdrHighlightBoost) ?? 0.0
        lutPath = try c.decodeIfPresent(String.self, forKey: .lutPath)
        lutIntensity = try c.decodeIfPresent(Float.self, forKey: .lutIntensity) ?? 1.0
        metalFXUpscalingEnabled = try c.decodeIfPresent(Bool.self, forKey: .metalFXUpscalingEnabled) ?? true
        sharpening = try c.decodeIfPresent(Float.self, forKey: .sharpening) ?? 0.2
        debandingEnabled = try c.decodeIfPresent(Bool.self, forKey: .debandingEnabled) ?? true
        aspectMode = try c.decodeIfPresent(AspectMode.self, forKey: .aspectMode) ?? .fit
        overscanCrop = try c.decodeIfPresent(Float.self, forKey: .overscanCrop) ?? 0.0
        customZoom = try c.decodeIfPresent(Float.self, forKey: .customZoom) ?? 1.0
        rotation = try c.decodeIfPresent(RotationAngle.self, forKey: .rotation) ?? .deg0
        mirrorMode = try c.decodeIfPresent(MirrorMode.self, forKey: .mirrorMode) ?? .auto
        splitScreenComparison = try c.decodeIfPresent(Bool.self, forKey: .splitScreenComparison) ?? false
        splitScreenPosition = try c.decodeIfPresent(Float.self, forKey: .splitScreenPosition) ?? 0.5
        crtEnabled = try c.decodeIfPresent(Bool.self, forKey: .crtEnabled) ?? false
        scanlineIntensity = try c.decodeIfPresent(Float.self, forKey: .scanlineIntensity) ?? 0.35
        apertureGrille = try c.decodeIfPresent(Float.self, forKey: .apertureGrille) ?? 0.2
        screenCurvature = try c.decodeIfPresent(Float.self, forKey: .screenCurvature) ?? 0.08
        frameGenEnabled = try c.decodeIfPresent(Bool.self, forKey: .frameGenEnabled) ?? false
        staticSceneThreshold = try c.decodeIfPresent(Float.self, forKey: .staticSceneThreshold) ?? 0.0003
        targetRefreshRate = try c.decodeIfPresent(RefreshRateLock.self, forKey: .targetRefreshRate) ?? .auto
        frameGenBackend = try c.decodeIfPresent(FrameGenBackend.self, forKey: .frameGenBackend) ?? .metalWarp
        frameGenTarget = try c.decodeIfPresent(FrameGenTarget.self, forKey: .frameGenTarget) ?? .double
        hudProtectionEnabled = try c.decodeIfPresent(Bool.self, forKey: .hudProtectionEnabled) ?? true
        protectBottomLeftHUD = try c.decodeIfPresent(Bool.self, forKey: .protectBottomLeftHUD) ?? true
        protectTopRightHUD = try c.decodeIfPresent(Bool.self, forKey: .protectTopRightHUD) ?? true
        cutsceneAutoPauseEnabled = try c.decodeIfPresent(Bool.self, forKey: .cutsceneAutoPauseEnabled) ?? true
        audioDelayMs = try c.decodeIfPresent(Double.self, forKey: .audioDelayMs) ?? 0.0
        audioEQPreset = try c.decodeIfPresent(AudioEQPreset.self, forKey: .audioEQPreset) ?? .flat
        muteWhenUnfocused = try c.decodeIfPresent(Bool.self, forKey: .muteWhenUnfocused) ?? false
        pauseWhenMinimized = try c.decodeIfPresent(Bool.self, forKey: .pauseWhenMinimized) ?? true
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
