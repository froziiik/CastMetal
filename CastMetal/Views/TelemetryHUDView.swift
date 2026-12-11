import SwiftUI

/// Minimalist, customizable corner overlay (`⌘I`) showing only the metrics the user enabled.
struct TelemetryHUDView: View {
    let formatSummary: String
    let telemetry: TelemetrySnapshot
    let frameGenEnabled: Bool
    let frameGenTarget: FrameGenTarget
    let hudSettings: HUDSettings

    private var hasAnyMetricRow: Bool {
        hudSettings.showFPS || hudSettings.showLatency || hudSettings.showGPUTime
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if hudSettings.showResolution || frameGenEnabled || telemetry.isMetalFXActive {
                HStack(spacing: 8) {
                    if hudSettings.showResolution {
                        Text(formatSummary.isEmpty ? "IDLE" : formatSummary)
                            .font(.system(size: 11, weight: .medium, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    if telemetry.isMetalFXActive {
                        badge("MetalFX", tint: .blue)
                    }
                    if frameGenEnabled {
                        switch telemetry.pauseReason {
                        case .none:
                            badge("FG \(frameGenTarget.rawValue)", tint: .green)
                        case .staticScene:
                            badge("FG PAUSED", tint: .orange)
                        case .cutscene:
                            badge("CUTSCENE", tint: .purple)
                        }
                    }
                }
            }

            if hasAnyMetricRow {
                HStack(spacing: 16) {
                    if hudSettings.showFPS {
                        metricColumn(
                            label: frameGenEnabled ? "IN FPS" : "FPS",
                            value: String(format: "%.1f", telemetry.inputFPS)
                        )
                        if frameGenEnabled {
                            metricColumn(
                                label: "OUT FPS",
                                value: String(format: "%.1f", telemetry.outputFPS)
                            )
                        }
                    }
                    if hudSettings.showLatency {
                        metricColumn(
                            label: "LATENCY",
                            value: String(format: "%.1f ms", telemetry.pipelineLatencyMs)
                        )
                    }
                    if hudSettings.showGPUTime {
                        metricColumn(
                            label: "GPU",
                            value: String(format: "%.2f ms", telemetry.gpuTimeMs)
                        )
                    }
                }
            }

            if hudSettings.showFrameTimeGraph {
                frameTimeGraph
                    .frame(width: 220, height: 32)
            }
        }
        .padding(12)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 10))
    }

    private func metricColumn(label: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(label)
                .font(.system(size: 10, weight: .medium, design: .monospaced))
                .foregroundStyle(.tertiary)
            Text(value)
                .font(.system(size: 12, weight: .medium, design: .monospaced))
                .foregroundStyle(.primary)
                .contentTransition(.numericText())
        }
    }

    private func badge(_ text: String, tint: Color) -> some View {
        Text(text)
            .font(.system(size: 10, weight: .medium, design: .monospaced))
            .foregroundStyle(tint)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(tint.opacity(0.15), in: RoundedRectangle(cornerRadius: 4))
    }

    private var frameTimeGraph: some View {
        Canvas { context, size in
            let samples = telemetry.frameTimesMs
            guard samples.count >= 2 else { return }

            let maxMs = max(33.3, samples.max() ?? 33.3)
            let stepX = size.width / CGFloat(max(1, samples.count - 1))

            let refY = size.height * (1.0 - CGFloat(min(1.0, 16.67 / maxMs)))
            var refPath = Path()
            refPath.move(to: CGPoint(x: 0, y: refY))
            refPath.addLine(to: CGPoint(x: size.width, y: refY))
            context.stroke(
                refPath,
                with: .color(.secondary.opacity(0.3)),
                style: StrokeStyle(lineWidth: 1, dash: [3, 3])
            )

            var path = Path()
            for (index, ms) in samples.enumerated() {
                let x = CGFloat(index) * stepX
                let normalized = min(1.0, max(0.0, ms / maxMs))
                let y = size.height * (1.0 - CGFloat(normalized))
                if index == 0 {
                    path.move(to: CGPoint(x: x, y: y))
                } else {
                    path.addLine(to: CGPoint(x: x, y: y))
                }
            }
            context.stroke(path, with: .color(.green), lineWidth: 1.5)
        }
    }
}
