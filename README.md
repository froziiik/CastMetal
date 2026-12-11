<div align="center">

<img src="docs/icon.png" width="128" height="128" alt="CastMetal App Icon" />

# CastMetal

**Zero-latency native macOS HDMI / UVC capture card monitor with MetalFX upscaling, adaptive motion-compensated frame generation, and XDR highlight boost.**

[![macOS 14+](https://img.shields.io/badge/macOS-14.0%2B-000000?style=flat-square&logo=apple&logoColor=white)](https://github.com/froziiik/CastMetal/releases/latest)
[![Universal](https://img.shields.io/badge/Arch-Apple%20Silicon%20%26%20Intel-111111?style=flat-square)](https://github.com/froziiik/CastMetal/releases/latest)
[![Swift 6](https://img.shields.io/badge/Swift-6.0-F05138?style=flat-square&logo=swift&logoColor=white)](https://swift.org)
[![Metal](https://img.shields.io/badge/GPU-Metal%20%26%20MetalFX-5E5CE6?style=flat-square)](https://developer.apple.com/metal/)
[![Release](https://img.shields.io/github/v/release/froziiik/CastMetal?style=flat-square&color=30D158)](https://github.com/froziiik/CastMetal/releases/latest)
[![License](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0-orange?style=flat-square)](LICENSE)

[Download Latest](https://github.com/froziiik/CastMetal/releases/latest) · [Features](#features) · [Architecture](#pipeline) · [Shortcuts](#keyboard-shortcuts) · [Build from Source](#building-from-source)

</div>

---

CastMetal turns your MacBook or Apple Silicon Mac into a dedicated, distraction-free external monitor for game consoles (Xbox, PlayStation, Switch) and HDMI sources. It bypasses bloated capture software and video encoding queues, mapping raw UVC frames straight into unified GPU memory for near-monitor latency.

## Features

### Capture & Sources
- **Zero-Buffer UVC Capture:** Detects external USB/HDMI capture cards with hot-plug support and locks the highest supported resolution and frame-rate tier (e.g., `1080p60` / `4K60`) with `alwaysDiscardsLateVideoFrames = true`.
- **Source Blacklisting:** Permanently hide unwanted cameras or mics (FaceTime HD, Continuity Camera, virtual cams) and restore them anytime in **Settings ▸ Sources**.

### Metal, MetalFX & XDR Image Pipeline
- **Zero-Copy GPU Rendering:** Wraps `CVPixelBuffer`s directly into Metal textures via `CVMetalTextureCache` (`BGRA` & bi-planar `YCbCr` BT.709/BT.601) onto a `CAMetalLayer`.
- **MetalFX Spatial Upscaling:** Edge-aware `MTLFXSpatialScaler` upscaling for razor-sharp console feeds on Retina displays.
- **Perceptual SDR → XDR Highlight Boost:** Uses `rgba16Float` / `extendedSRGB` EDR headroom to push neon signs, headlights, sunsets, and explosions into XDR brightness without washing out shadows.
- **CAS Sharpening, 8-Bit De-Banding & 3D LUTs (`.cube`):** Zero-ringing Contrast-Adaptive Sharpening for soft TAA/dynamic-resolution games, gradient de-banding for clean night skies, and custom GPU `.cube` 3D LUT color grading.
- **Live Before / After Split-Screen (`⌘\`):** Drag a vertical wipe directly across the live video feed to compare raw HDMI against your active shaders.
- **HDMI RGB Range & Retro CRT:** Toggle RGB Limited (`16–235`) vs Full (`0–255`), contrast, vibrance, or enable an optional **Retro CRT** shader (scanlines, aperture grille, subtle curvature).
- **Framing, Overscan & TATE Mode:** Switch between `16:9 Fit`, `Fill Below Notch`, and `Full Fill`, trim console overscan borders, zoom, or rotate `90° / 180° / 270°` for vertical arcade games.

### Motion-Compensated Frame Generation
- **2×, 3×, 4×, or Adaptive (`⌘G`):** Choose a target under **Settings → Motion → Frame Generation** with the **Metal Optical Flow** engine. For example, 30 FPS can target 90 or 120 FPS, and 60 FPS can target 180 or 240 FPS. Adaptive targets the display’s refresh rate. The optional macOS 26+ MetalFX frame interpolator runs at 2×.
- **HUD & Minimap Anti-Ghosting:** Automatic static-UI detection plus optional **Bottom-Left Minimap** and **Top-Right HUD** safe zones keep UI elements razor-sharp while the 3D world interpolates smoothly.
- **Cutscene & Static Scene Auto-Pause:** Automatically pauses interpolation during letterboxed cutscenes, pause menus, and loading screens.
- **Refresh Lock:** Cap the target at 60, 90, 120, 144, 160, 165, 180, 240, or 360 Hz. Actual output depends on the active display mode, capture rate, and GPU workload.

### Headphone Audio & Lip-Sync
- **Dedicated Audio Output Routing:** Route console audio directly to wired/Bluetooth headphones, AirPods, or USB DACs independently of macOS system sound, with automatic `AVAudioEngine` hot-plug recovery.
- **Lip-Sync Ring-Buffer Delay:** Lock-free stereo Float32 ring buffer with a live **0 – 250 ms** delay offset slider.
- **Headphone EQ, Night Mode & Live Peak Meter:** Built-in `AVAudioUnitEQ` + Dynamics Processor with **Flat**, **Night Mode**, **Cinema Bass**, and **Dialogue Clarity** presets, plus a live stereo L/R peak meter and **Mute When Unfocused**.

### Borderless Monitor & Sharing
- **Pure Borderless Viewer:** Unobstructed video canvas controlled from the top-bar menu (`MenuBarExtra`) and native macOS **Settings (`⌘,`)**.
- **Display & Comfort:** Instant **Borderless Fullscreen** (`⌘F` / double-click / `Esc`) with auto-hiding cursor, **Picture-in-Picture** (`⌘P`), and `IOPMAssertion` display-sleep prevention while streaming.
- **Customizable Info / FPS HUD (`⌘I`):** Toggle individual metrics (FPS, resolution, latency, GPU time, frame-time sparkline) and choose any corner.
- **Recording, Replays, Screenshots & Updates:** Record full-length HEVC/MP4 sessions (`⇧⌘R`), save 30s MP4 replays (`⌘R`) or Discord-ready `< 10 MB` clips, save lossless PNGs (`⌘S`) or copy to clipboard (`⇧⌘C`), switch per-game profiles (`⌘1`–`⌘3`), and check for GitHub updates directly from the menu bar.

## Pipeline

```mermaid
flowchart LR
    A["HDMI / UVC Capture"] --> B["CVMetalTextureCache"]
    B --> C["Color & RGB Range"]
    C --> D["Frame Gen\n(Optical Flow + HUD Mask)"]
    D --> E["MetalFX Upscaler"]
    E --> F["CAS · De-Band · XDR · CRT"]
    F --> G["CAMetalLayer"]
    A --> H["PCM Ring Buffer\n(0–250ms Delay)"]
    H --> I["EQ / Night Mode"]
    I --> J["Headphones / Speakers"]
```

## Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `⌘,` | Open Settings |
| `⌘F` / Double-Click | Toggle Borderless Fullscreen (`Esc` to exit) |
| `⌘P` | Toggle Picture-in-Picture Mode |
| `⌘I` | Toggle Customizable FPS & Info HUD |
| `⌘G` | Toggle Frame Generation |
| `⌘\` | Toggle Live Before / After Split-Screen |
| `⇧⌘R` | Start / Stop Full-Length Gameplay Recording (MP4) |
| `⌘S` | Save Lossless PNG Screenshot (`~/Pictures/CastMetal/`) |
| `⇧⌘C` | Copy Screenshot to Clipboard |
| `⌘R` | Save 30s Replay Clip (`~/Movies/CastMetal/`) |
| `⇧⌘M` | Mute / Unmute Audio |
| `⌘1` / `⌘2` / `⌘3` | Switch Per-Game Profiles |

## Installation

1. Download **CastMetal-1.1.2-macOS.dmg** (or `.zip`) from the [Releases](https://github.com/froziiik/CastMetal/releases/latest) page.
2. Drag `CastMetal.app` into `/Applications`.
3. Because builds are ad-hoc signed, if macOS Gatekeeper blocks the first launch, run:
   ```bash
   xattr -cr /Applications/CastMetal.app
   ```
   or right-click `CastMetal.app` → **Open**.

## Building from Source

**Requirements:** macOS 14.0+, Xcode 16+ (Xcode 26/27 for `.icon` assets), and optionally [XcodeGen](https://github.com/yonaskolb/XcodeGen).

```bash
git clone https://github.com/froziiik/CastMetal.git
cd CastMetal
open CastMetal.xcodeproj
```

Run the test suite from the terminal:

```bash
xcodebuild -project CastMetal.xcodeproj -scheme CastMetal -configuration Debug -destination 'platform=macOS' test
```

## License

CastMetal is licensed under the **[PolyForm Noncommercial License 1.0.0](LICENSE)**.  
You may use, modify, and share this software for personal, educational, or other noncommercial purposes. **Commercial use is not permitted.**
