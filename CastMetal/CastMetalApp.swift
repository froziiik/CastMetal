import AppKit
import SwiftUI

@main
struct CastMetalApp: App {
    @State private var captureManager = CaptureManager()
    @State private var fullscreenController = BorderlessFullscreenController()
    @State private var hudSettings = HUDSettings.load()

    var body: some Scene {
        WindowGroup("CastMetal", id: "viewer") {
            ContentView(
                captureManager: captureManager,
                fullscreenController: fullscreenController,
                hudSettings: hudSettings
            )
            .preferredColorScheme(.dark)
            .onChange(of: hudSettings) { _, newValue in
                newValue.save()
            }
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 1280, height: 720)
        .commands {
            CommandGroup(replacing: .newItem) {}

            CommandMenu("View") {
                Button(fullscreenController.isFullscreen
                       ? "Exit Borderless Fullscreen"
                       : "Enter Borderless Fullscreen") {
                    fullscreenController.toggle()
                }
                .keyboardShortcut("f", modifiers: .command)

                Button(fullscreenController.isPiPMode
                       ? "Exit Picture-in-Picture"
                       : "Picture-in-Picture Mode") {
                    fullscreenController.togglePiP()
                }
                .keyboardShortcut("p", modifiers: .command)

                Divider()

                Toggle("Show Info HUD", isOn: $hudSettings.isVisible)
                    .keyboardShortcut("i", modifiers: .command)

                Menu("HUD Metrics") {
                    Toggle("FPS Counter", isOn: $hudSettings.showFPS)
                    Toggle("Resolution & Format", isOn: $hudSettings.showResolution)
                    Toggle("Pipeline Latency", isOn: $hudSettings.showLatency)
                    Toggle("GPU Frame Time", isOn: $hudSettings.showGPUTime)
                    Toggle("Frame-Time Graph", isOn: $hudSettings.showFrameTimeGraph)
                }

                Divider()

                Button(captureManager.settings.frameGenEnabled
                       ? "Disable Frame Generation"
                       : "Enable Frame Generation (2x)") {
                    captureManager.toggleFrameGeneration()
                }
                .keyboardShortcut("g", modifiers: .command)

                Button(captureManager.settings.splitScreenComparison
                       ? "Disable Split-Screen Comparison"
                       : "Before / After Split-Screen") {
                    captureManager.toggleSplitScreenComparison()
                }
                .keyboardShortcut("\\", modifiers: .command)

                Button(captureManager.isMuted ? "Unmute Audio" : "Mute Audio") {
                    captureManager.isMuted.toggle()
                }
                .keyboardShortcut("m", modifiers: [.command, .shift])
            }

            CommandMenu("Capture") {
                Button(captureManager.isRecording
                       ? "Stop Recording (\(formatDuration(captureManager.recordingElapsedSeconds)))"
                       : "Start Recording (MP4)") {
                    captureManager.toggleRecording()
                }
                .keyboardShortcut("r", modifiers: [.command, .shift])

                Divider()

                Button("Save Lossless Screenshot (PNG)") {
                    captureManager.captureScreenshot()
                }
                .keyboardShortcut("s", modifiers: .command)

                Button("Copy Screenshot to Clipboard") {
                    captureManager.copyScreenshotToClipboard()
                }
                .keyboardShortcut("c", modifiers: [.command, .shift])

                Divider()

                Button("Save 30s Replay Clip (MP4)") {
                    captureManager.saveReplayClip()
                }
                .keyboardShortcut("r", modifiers: .command)

                Button("Export Discord Clip (< 10 MB)") {
                    captureManager.saveReplayClip(discordCompact: true)
                }

                Toggle("30s Rolling Replay Buffer", isOn: $captureManager.replayBufferEnabled)

                Divider()

                Button("Refresh Capture Devices") {
                    captureManager.refreshDevices(autoSelect: captureManager.selectedVideoDeviceID == nil)
                    captureManager.reconfigureSession()
                }
            }

            CommandMenu("Profiles") {
                ForEach(Array(captureManager.profileStore.profiles.enumerated()), id: \.element.id) { index, profile in
                    if index < 9 {
                        Button(profile.name) {
                            captureManager.applyProfile(profile.id)
                        }
                        .keyboardShortcut(KeyEquivalent(Character("\(index + 1)")), modifiers: .command)
                    } else {
                        Button(profile.name) {
                            captureManager.applyProfile(profile.id)
                        }
                    }
                }
            }
        }

        // Native macOS Settings window (⌘, or opened from Top Bar)
        Settings {
            SettingsView(
                captureManager: captureManager,
                hudSettings: $hudSettings
            )
        }

        // Top Bar Menu (MenuBarExtra) — primary control hub for borderless viewer
        MenuBarExtra {
            Text(captureManager.isRunning ? "Streaming: \(captureManager.activeFormatSummary)" : "CastMetal Idle")
                .font(.caption)

            Divider()

            SettingsLink {
                Text("Settings…")
            }
            .keyboardShortcut(",", modifiers: .command)

            Button("Show Viewer Window") {
                fullscreenController.bringWindowToFront()
            }

            Divider()

            Toggle("Info HUD (⌘I)", isOn: $hudSettings.isVisible)
            Toggle("FPS Counter", isOn: $hudSettings.showFPS)
                .disabled(!hudSettings.isVisible)

            Divider()

            Button(fullscreenController.isFullscreen ? "Exit Borderless Fullscreen" : "Borderless Fullscreen") {
                fullscreenController.toggle()
            }

            Button(fullscreenController.isPiPMode ? "Exit Picture-in-Picture" : "Picture-in-Picture") {
                fullscreenController.togglePiP()
            }

            Button(captureManager.settings.frameGenEnabled ? "Frame Generation: On (2x)" : "Frame Generation: Off") {
                captureManager.toggleFrameGeneration()
            }

            Button(captureManager.settings.splitScreenComparison ? "Split-Screen: On" : "Before / After Split-Screen") {
                captureManager.toggleSplitScreenComparison()
            }

            Divider()

            Button(captureManager.isRecording
                   ? "● Stop Recording (\(formatDuration(captureManager.recordingElapsedSeconds)))"
                   : "Start Recording (MP4)") {
                captureManager.toggleRecording()
            }

            Button("Save Screenshot (PNG)") {
                captureManager.captureScreenshot()
            }

            Button("Copy Screenshot to Clipboard") {
                captureManager.copyScreenshotToClipboard()
            }

            Button("Save 30s Replay (MP4)") {
                captureManager.saveReplayClip()
            }

            Button("Export Discord Clip (< 10 MB)") {
                captureManager.saveReplayClip(discordCompact: true)
            }

            Divider()

            Menu("Profiles") {
                ForEach(captureManager.profileStore.profiles) { profile in
                    Button {
                        captureManager.applyProfile(profile.id)
                    } label: {
                        Text(captureManager.profileStore.activeProfileID == profile.id
                             ? "✓ \(profile.name)"
                             : profile.name)
                    }
                }
            }

            Divider()

            Button("Check for Updates…") {
                Task {
                    await UpdateChecker.checkForUpdates()
                }
            }

            Button("Quit CastMetal") {
                NSApp.terminate(nil)
            }
            .keyboardShortcut("q", modifiers: .command)
        } label: {
            Image("MenuBarIcon")
                .renderingMode(.template)
                .accessibilityLabel("CastMetal")
        }
    }

    private func formatDuration(_ seconds: Int) -> String {
        String(format: "%02d:%02d", seconds / 60, seconds % 60)
    }
}
