# CastMetal

A native, zero-bloat macOS HDMI / UVC capture card monitor built with **Swift 6**, **SwiftUI**, **AVFoundation**, **Metal**, and **MetalFX**.

CastMetal turns your Mac into a low-latency external display for game consoles and HDMI sources with zero-copy GPU rendering, real-time motion-compensated frame generation, MetalFX spatial upscaling, lip-sync audio delay, and an unobstructed borderless viewer.

## Features

- **Zero-Latency UVC Capture (`AVFoundation`)**
  - Auto-detects external USB/UVC video and audio capture devices with hot-plug support.
  - Automatically locks the highest supported resolution and frame-rate tier (e.g., `1080p60` / `4K60`) with `alwaysDiscardsLateVideoFrames = true`.
  - Source blacklisting to permanently hide unwanted devices (built-in webcam, Continuity Camera, virtual cams, or built-in mics) and restore them anytime in Settings.
- **Zero-Copy Metal Rendering Pipeline**
  - Maps `CVPixelBuffer`s directly to GPU textures via `CVMetalTextureCache` (`BGRA` and bi-planar `YCbCr` BT.709/BT.601) and renders onto a `CAMetalLayer`.
  - HDMI **RGB Limited (16–235)** vs **Full (0–255)** range correction, contrast, luminance-preserving vibrance, SDR-to-HDR brightness boost, and EDR support.
  - **MetalFX Spatial Upscaling (`MTLFXSpatialScaler`)** for crisp Retina upscaling.
  - Optional **Retro CRT Shader** (scanlines, RGB aperture grille, subtle screen curvature).
- **Motion-Compensated Frame Generation (`⌘G`)**
  - GPU optical-flow estimation and bidirectional occlusion-aware warp synthesis (`t - 0.5`) to double effective frame rate (e.g., 30→60 FPS or 60→120 FPS), plus an optional macOS 26+ `MTLFXFrameInterpolator` backend.
  - **Static Scene Auto-Pause** pauses interpolation on pause menus and loading screens.
  - Paced presentation with `60Hz / 90Hz / 120Hz` refresh lock.
- **Audio Lip-Sync Delay (`AVAudioEngine`)**
  - Routes capture audio through a lock-free stereo Float32 ring buffer with a live **0 ms – 250 ms** delay offset slider, mute, and volume controls.
- **Pure Borderless Monitor Experience**
  - Unobstructed viewer window with all controls moved to the top-bar menu (`MenuBarExtra`) and native macOS **Settings (`⌘,`)**.
  - Instant **Borderless Fullscreen** (`⌘F` or double-click, `Esc` to exit) with automatic cursor hiding.
  - Floating **Picture-in-Picture** mode (`⌘P`) and `IOPMAssertion` display-sleep prevention while streaming.
  - Customizable **Info / FPS HUD (`⌘I`)** — individually toggle FPS, resolution, latency, GPU time, frame-time graph, and screen corner.
  - **Lossless PNG Screenshots (`⌘S`)**, **30-second Rolling Replay Buffer (`⌘R`)**, and **Per-Game Profiles (`⌘1`–`⌘3`)**.

## Keyboard Shortcuts

| Shortcut | Action |
| --- | --- |
| `⌘,` | Open Settings |
| `⌘F` / Double-Click | Toggle Borderless Fullscreen (`Esc` to exit) |
| `⌘P` | Toggle Picture-in-Picture Mode |
| `⌘I` | Toggle Info / FPS HUD |
| `⌘G` | Toggle 2x Frame Generation |
| `⌘S` | Save Lossless PNG Screenshot (`~/Pictures/CastMetal/`) |
| `⇧⌘C` | Copy Screenshot to Clipboard |
| `⌘R` | Save 30s Replay Clip (`~/Movies/CastMetal/`) |
| `⇧⌘M` | Mute / Unmute Audio |
| `⌘1` / `⌘2` / `⌘3` | Switch Per-Game Profiles |

## Requirements

- macOS 14.0+ (Apple Silicon recommended; macOS 26+ for optional `MTLFXFrameInterpolator` backend)
- Xcode 16+ (or Xcode 26/27 for Icon Composer `.icon` assets)
- [XcodeGen](https://github.com/yonaskolb/XcodeGen) (optional, for regenerating `CastMetal.xcodeproj` from `project.yml`)

## Building from Source

```bash
git clone https://github.com/froziiik/CastMetal.git
cd CastMetal
open CastMetal.xcodeproj
```

Or build and run tests from the command line:

```bash
xcodebuild -project CastMetal.xcodeproj -scheme CastMetal -configuration Debug -destination 'platform=macOS' test
```

## License

CastMetal is licensed under the **PolyForm Noncommercial License 1.0.0** — see [LICENSE](LICENSE) for details.  
You may use, modify, and share this software for personal, educational, or other noncommercial purposes. **Commercial use is not permitted.**
