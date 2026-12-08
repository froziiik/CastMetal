import AppKit
import SwiftUI

struct ContentView: View {
    @Bindable var captureManager: CaptureManager
    @Bindable var fullscreenController: BorderlessFullscreenController
    let hudSettings: HUDSettings

    @State private var hideCursorTask: Task<Void, Never>?

    var body: some View {
        ZStack {
            // Pure, unobstructed zero-latency Metal video surface
            MetalVideoView(
                renderer: captureManager.renderer,
                onDoubleClick: {
                    fullscreenController.toggle()
                },
                onPointerActivity: {
                    scheduleCursorHide()
                }
            )
            .ignoresSafeArea()

            // Empty / permission / error overlay when not actively streaming
            if !captureManager.isRunning {
                statusOverlay
            }

            // Optional user-configurable FPS & Info HUD (⌘I)
            if hudSettings.isVisible {
                positionedHUD
                    .transition(.opacity)
            }

            // Brief transient toast (screenshots, replays, hotkeys)
            if let toast = captureManager.toastMessage {
                VStack {
                    Text(toast)
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(.primary)
                        .padding(.horizontal, 16)
                        .padding(.vertical, 8)
                        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 10))
                        .padding(.top, fullscreenController.isFullscreen ? 20 : 32)
                    Spacer()
                }
                .transition(.opacity)
            }
        }
        .frame(minWidth: 640, minHeight: 360)
        .background(Color.black)
        .background(
            WindowAccessor { window in
                fullscreenController.attach(window: window)
            }
        )
        .task {
            captureManager.onExternalCaptureConnected = { [weak fullscreenController] in
                fullscreenController?.bringWindowToFront()
            }
            await captureManager.start()
        }
        .onDisappear {
            hideCursorTask?.cancel()
            fullscreenController.teardown()
            captureManager.stop()
        }
    }

    // MARK: - Positioned Info HUD

    private var positionedHUD: some View {
        let topInset: CGFloat = fullscreenController.isFullscreen ? 20 : 32
        return VStack {
            if hudSettings.corner == .bottomLeft || hudSettings.corner == .bottomRight {
                Spacer()
            }
            HStack {
                if hudSettings.corner == .topRight || hudSettings.corner == .bottomRight {
                    Spacer()
                }
                TelemetryHUDView(
                    formatSummary: captureManager.activeFormatSummary,
                    telemetry: captureManager.telemetry,
                    frameGenEnabled: captureManager.settings.frameGenEnabled,
                    hudSettings: hudSettings
                )
                .padding(.top, (hudSettings.corner == .topLeft || hudSettings.corner == .topRight) ? topInset : 0)
                .padding(.bottom, (hudSettings.corner == .bottomLeft || hudSettings.corner == .bottomRight) ? 20 : 0)
                .padding(.horizontal, 20)
                if hudSettings.corner == .topLeft || hudSettings.corner == .bottomLeft {
                    Spacer()
                }
            }
            if hudSettings.corner == .topLeft || hudSettings.corner == .topRight {
                Spacer()
            }
        }
    }

    // MARK: - Status Overlay

    @ViewBuilder
    private var statusOverlay: some View {
        VStack(spacing: 12) {
            if captureManager.cameraPermission == .denied {
                Image(systemName: "video.slash")
                    .font(.system(size: 32, weight: .light))
                    .foregroundStyle(.secondary)
                Text("Camera Access Required")
                    .font(.system(size: 17, weight: .medium))
                    .foregroundStyle(.primary)
                Text("Allow camera access in System Settings to receive video from UVC capture devices.")
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 320)
                Button("Open Privacy Settings") {
                    if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera") {
                        NSWorkspace.shared.open(url)
                    }
                }
                .buttonStyle(.borderedProminent)
                .padding(.top, 4)
            } else if let errorMessage = captureManager.errorMessage {
                Image(systemName: "exclamationmark.triangle")
                    .font(.system(size: 32, weight: .light))
                    .foregroundStyle(.secondary)
                Text("Capture Error")
                    .font(.system(size: 17, weight: .medium))
                    .foregroundStyle(.primary)
                Text(errorMessage)
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 340)
            } else {
                Image(systemName: "tv")
                    .font(.system(size: 32, weight: .light))
                    .foregroundStyle(.secondary)
                Text("No Capture Signal")
                    .font(.system(size: 17, weight: .medium))
                    .foregroundStyle(.primary)
                Text("Connect an external HDMI / UVC capture card or choose a source in Settings (⌘,).")
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 320)
                SettingsLink {
                    Text("Open Settings…")
                }
                .buttonStyle(.borderedProminent)
                .padding(.top, 4)
            }
        }
        .padding(24)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 10))
    }

    // MARK: - Fullscreen Cursor Auto-Hide

    private func scheduleCursorHide() {
        hideCursorTask?.cancel()
        guard fullscreenController.isFullscreen, captureManager.isRunning else { return }
        hideCursorTask = Task { @MainActor in
            try? await Task.sleep(for: .seconds(2.0))
            guard !Task.isCancelled, fullscreenController.isFullscreen, captureManager.isRunning else { return }
            NSCursor.setHiddenUntilMouseMoves(true)
        }
    }
}
