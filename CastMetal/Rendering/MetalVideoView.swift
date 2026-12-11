import AppKit
import Metal
import QuartzCore
import SwiftUI

/// Direct `CAMetalLayer`-backed `NSView` for zero-latency frame presentation.
final class MetalLayerHostView: NSView, @preconcurrency CAMetalDisplayLinkDelegate {
    var onDoubleClick: (() -> Void)?
    var onPointerActivity: (() -> Void)?
    var onNotchFractionChange: ((Float) -> Void)?

    private var trackingArea: NSTrackingArea?
    private var displayLink: CAMetalDisplayLink?
    private weak var renderer: MetalVideoRenderer?
    private var displayPaced = false

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layerContentsRedrawPolicy = .duringViewResize
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func makeBackingLayer() -> CALayer {
        let metalLayer = CAMetalLayer()
        metalLayer.pixelFormat = .bgra8Unorm
        metalLayer.framebufferOnly = true
        metalLayer.maximumDrawableCount = 2
        metalLayer.displaySyncEnabled = false
        metalLayer.presentsWithTransaction = false
        metalLayer.backgroundColor = NSColor.black.cgColor
        return metalLayer
    }

    var metalLayer: CAMetalLayer? {
        layer as? CAMetalLayer
    }

    override func layout() {
        super.layout()
        updateDrawableSize()
    }

    override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        updateDrawableSize()
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        updateDrawableSize()
        updateDisplayLink()
    }

    func configureDisplayLink(renderer: MetalVideoRenderer?, enabled: Bool) {
        self.renderer = renderer
        displayPaced = enabled
        updateDisplayLink()
    }

    private func updateDisplayLink() {
        guard displayPaced, window != nil, renderer != nil, let metalLayer else {
            displayLink?.invalidate()
            displayLink = nil
            return
        }
        guard displayLink == nil else { return }
        let link = CAMetalDisplayLink(metalLayer: metalLayer)
        link.delegate = self
        link.add(to: .main, forMode: .common)
        displayLink = link
    }

    func metalDisplayLink(_ link: CAMetalDisplayLink, needsUpdate update: CAMetalDisplayLink.Update) {
        guard let rate = window?.screen?.maximumFramesPerSecond, rate > 0 else { return }
        renderer?.presentDisplayFrame(
            drawable: update.drawable,
            timestamp: update.targetTimestamp,
            displayRate: Double(rate)
        )
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let trackingArea {
            removeTrackingArea(trackingArea)
        }
        let area = NSTrackingArea(
            rect: bounds,
            options: [.mouseMoved, .mouseEnteredAndExited, .activeAlways, .inVisibleRect],
            owner: self,
            userInfo: nil
        )
        addTrackingArea(area)
        trackingArea = area
    }

    override func mouseMoved(with event: NSEvent) {
        super.mouseMoved(with: event)
        onPointerActivity?()
    }

    override func mouseDown(with event: NSEvent) {
        super.mouseDown(with: event)
        onPointerActivity?()
        if event.clickCount == 2 {
            onDoubleClick?()
        }
    }

    private func updateDrawableSize() {
        guard let metalLayer else { return }
        let scale = window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2.0
        metalLayer.contentsScale = scale
        let width = max(1, (bounds.width * scale).rounded())
        let height = max(1, (bounds.height * scale).rounded())
        let targetSize = CGSize(width: width, height: height)
        if metalLayer.drawableSize != targetSize {
            metalLayer.drawableSize = targetSize
        }
        if let screen = window?.screen ?? NSScreen.main, bounds.height > 1 {
            let notchHeight = screen.safeAreaInsets.top
            let fraction = Float(notchHeight / bounds.height)
            onNotchFractionChange?(fraction)
        } else {
            onNotchFractionChange?(0)
        }
    }
}

struct MetalVideoView: NSViewRepresentable {
    let renderer: MetalVideoRenderer?
    let displayPaced: Bool
    var onDoubleClick: () -> Void
    var onPointerActivity: () -> Void

    func makeNSView(context: Context) -> MetalLayerHostView {
        let view = MetalLayerHostView(frame: .zero)
        if let metalLayer = view.metalLayer, let renderer {
            metalLayer.device = renderer.device
            renderer.attach(layer: metalLayer)
        }
        view.onDoubleClick = onDoubleClick
        view.onPointerActivity = onPointerActivity
        view.onNotchFractionChange = { [weak renderer] fraction in
            renderer?.setTopNotchFraction(fraction)
        }
        view.configureDisplayLink(renderer: renderer, enabled: displayPaced)
        return view
    }

    func updateNSView(_ nsView: MetalLayerHostView, context: Context) {
        nsView.onDoubleClick = onDoubleClick
        nsView.onPointerActivity = onPointerActivity
        nsView.onNotchFractionChange = { [weak renderer] fraction in
            renderer?.setTopNotchFraction(fraction)
        }
        if let metalLayer = nsView.metalLayer, let renderer {
            if metalLayer.device == nil {
                metalLayer.device = renderer.device
            }
            renderer.attach(layer: metalLayer)
        }
        nsView.configureDisplayLink(renderer: renderer, enabled: displayPaced)
    }

    static func dismantleNSView(_ nsView: MetalLayerHostView, coordinator: ()) {
        nsView.onDoubleClick = nil
        nsView.onPointerActivity = nil
        nsView.configureDisplayLink(renderer: nil, enabled: false)
    }
}
