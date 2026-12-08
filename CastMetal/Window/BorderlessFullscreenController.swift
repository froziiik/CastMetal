import AppKit
import Observation
import SwiftUI

/// Controls instant borderless fullscreen and always-on-top Picture-in-Picture (PiP) floating mode.
@MainActor
@Observable
final class BorderlessFullscreenController {
    private(set) var isFullscreen = false
    private(set) var isPiPMode = false

    private weak var window: NSWindow?
    private var savedFrame: NSRect?
    private var savedStyleMask: NSWindow.StyleMask = [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView]
    private var savedPresentationOptions: NSApplication.PresentationOptions = []
    private var savedCollectionBehavior: NSWindow.CollectionBehavior = []
    private var keyMonitor: Any?
    private var windowObservers: [NSObjectProtocol] = []

    var onOcclusionChange: ((Bool) -> Void)?

    func attach(window: NSWindow) {
        guard self.window !== window else { return }
        self.window = window

        window.backgroundColor = .black
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.isMovableByWindowBackground = true
        window.styleMask.insert(.fullSizeContentView)

        installKeyMonitorIfNeeded()
        observeWindowVisibility(window)
    }

    func bringWindowToFront() {
        NSApp.activate(ignoringOtherApps: true)
        window?.makeKeyAndOrderFront(nil)
    }

    // MARK: - Borderless Fullscreen

    func toggle() {
        if isFullscreen {
            exitFullscreen()
        } else {
            enterFullscreen()
        }
    }

    func enterFullscreen() {
        guard !isFullscreen, let window else { return }
        if isPiPMode {
            exitPiPMode()
        }
        guard let screen = window.screen ?? NSScreen.main else { return }

        savedFrame = window.frame
        savedStyleMask = window.styleMask
        savedPresentationOptions = NSApp.presentationOptions

        window.styleMask = [.borderless]
        window.hasShadow = false
        window.isMovableByWindowBackground = false
        NSApp.presentationOptions = [.hideMenuBar, .hideDock]
        window.setFrame(screen.frame, display: true)
        window.makeKeyAndOrderFront(nil)

        isFullscreen = true
    }

    func exitFullscreen() {
        guard isFullscreen, let window else { return }

        NSApp.presentationOptions = savedPresentationOptions
        window.styleMask = savedStyleMask
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.hasShadow = true
        window.isMovableByWindowBackground = true

        if let savedFrame {
            window.setFrame(savedFrame, display: true)
        }
        window.makeKeyAndOrderFront(nil)
        NSCursor.setHiddenUntilMouseMoves(false)

        isFullscreen = false
    }

    // MARK: - Picture-in-Picture (PiP) Floating Mode

    func togglePiP() {
        if isPiPMode {
            exitPiPMode()
        } else {
            enterPiPMode()
        }
    }

    func enterPiPMode() {
        guard !isPiPMode, let window else { return }
        if isFullscreen {
            exitFullscreen()
        }
        guard let screen = window.screen ?? NSScreen.main else { return }

        savedFrame = window.frame
        savedCollectionBehavior = window.collectionBehavior

        let pipWidth: CGFloat = 480
        let pipHeight: CGFloat = 270
        let margin: CGFloat = 24
        let visible = screen.visibleFrame
        let pipRect = NSRect(
            x: visible.maxX - pipWidth - margin,
            y: visible.minY + margin,
            width: pipWidth,
            height: pipHeight
        )

        window.level = .floating
        window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        window.aspectRatio = NSSize(width: 16, height: 9)
        window.minSize = NSSize(width: 320, height: 180)
        window.setFrame(pipRect, display: true, animate: true)
        window.makeKeyAndOrderFront(nil)

        isPiPMode = true
    }

    func exitPiPMode() {
        guard isPiPMode, let window else { return }

        window.level = .normal
        window.collectionBehavior = savedCollectionBehavior
        window.resizeIncrements = NSSize(width: 1, height: 1)
        window.minSize = NSSize(width: 640, height: 360)

        if let savedFrame {
            window.setFrame(savedFrame, display: true, animate: true)
        }
        window.makeKeyAndOrderFront(nil)

        isPiPMode = false
    }

    func teardown() {
        if isFullscreen {
            exitFullscreen()
        }
        if isPiPMode {
            exitPiPMode()
        }
        if let keyMonitor {
            NSEvent.removeMonitor(keyMonitor)
            self.keyMonitor = nil
        }
        for observer in windowObservers {
            NotificationCenter.default.removeObserver(observer)
        }
        windowObservers.removeAll()
    }

    private func observeWindowVisibility(_ window: NSWindow) {
        for observer in windowObservers {
            NotificationCenter.default.removeObserver(observer)
        }
        windowObservers.removeAll()

        let nc = NotificationCenter.default
        let update: @Sendable (Notification) -> Void = { [weak self, weak window] _ in
            Task { @MainActor [weak self, weak window] in
                guard let self, let window else { return }
                let occluded = window.isMiniaturized || !window.occlusionState.contains(.visible)
                self.onOcclusionChange?(occluded)
            }
        }

        windowObservers = [
            nc.addObserver(forName: NSWindow.didMiniaturizeNotification, object: window, queue: .main, using: update),
            nc.addObserver(forName: NSWindow.didDeminiaturizeNotification, object: window, queue: .main, using: update),
            nc.addObserver(forName: NSWindow.didChangeOcclusionStateNotification, object: window, queue: .main, using: update)
        ]
    }

    private func installKeyMonitorIfNeeded() {
        guard keyMonitor == nil else { return }
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard let self else { return event }
            if event.keyCode == 53, self.isFullscreen {
                Task { @MainActor in
                    self.exitFullscreen()
                }
                return nil
            }
            if event.modifierFlags.intersection(.deviceIndependentFlagsMask) == .command,
               event.charactersIgnoringModifiers?.lowercased() == "f" {
                Task { @MainActor in
                    self.toggle()
                }
                return nil
            }
            return event
        }
    }
}

/// Captures the hosting `NSWindow` for `BorderlessFullscreenController`.
struct WindowAccessor: NSViewRepresentable {
    let onWindowAvailable: (NSWindow) -> Void

    func makeNSView(context: Context) -> NSView {
        let view = NSView(frame: .zero)
        DispatchQueue.main.async { [weak view] in
            if let window = view?.window {
                onWindowAvailable(window)
            }
        }
        return view
    }

    func updateNSView(_ nsView: NSView, context: Context) {
        DispatchQueue.main.async { [weak nsView] in
            if let window = nsView?.window {
                onWindowAvailable(window)
            }
        }
    }
}
