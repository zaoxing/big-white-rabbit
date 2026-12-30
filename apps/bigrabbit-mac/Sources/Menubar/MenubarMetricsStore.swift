// Shared model behind the menubar metric item (AVG) and its popover. The stats poller feeds one applyTick() per poll cycle; the
// status-item glyphs and any open popover read the latest rates plus a
// fixed-capacity history window for the activity graphs.

import Foundation
import Observation

/// Aggregate throughput reading for one metric item.
struct MetricRates: Equatable, Sendable {
    /// Prompt-processing speed in tok/s. nil = unknown (fetch failed or
    /// server off) — distinct from an idle 0.
    var promptTps: Double?
    /// Token-generation speed in tok/s.
    var generationTps: Double?
}

@MainActor
@Observable
final class MenubarMetricsStore {
    enum Kind: String, CaseIterable, Sendable {
        case average
    }

    struct Series: Equatable, Sendable {
        var promptTps: [Double] = []
        var generationTps: [Double] = []
    }

    /// Samples kept per series — at the default 1 s cadence the activity
    /// graphs cover the last minute.
    nonisolated static let historyCapacity = 60

    private(set) var rates: [Kind: MetricRates] = [:]
    private(set) var history: [Kind: Series] = [:]
    private(set) var serverIsRunning = false

    /// One call per poller tick. Unknown readings surface as nil rates (the
    /// glyph shows "–") but roll a 0 into the history so the graph timeline
    /// stays contiguous.
    func applyTick(average: MetricRates?, serverRunning: Bool) {
        serverIsRunning = serverRunning
        record(.average, average)
    }

    /// Server transitioned to stopped/failed: blank the readings and freeze
    /// the history where it was.
    func markServerStopped() {
        serverIsRunning = false
        rates = [:]
    }

    private func record(_ kind: Kind, _ reading: MetricRates?) {
        rates[kind] = reading
        var series = history[kind] ?? Series()
        Self.append(&series.promptTps, reading?.promptTps ?? 0)
        Self.append(&series.generationTps, reading?.generationTps ?? 0)
        history[kind] = series
    }

    nonisolated static func append(_ series: inout [Double], _ value: Double) {
        series.append(value)
        let overflow = series.count - historyCapacity
        if overflow > 0 {
            series.removeFirst(overflow)
        }
    }
}

// MARK: - Rate aggregation (pure, unit-testable)

extension MenubarMetricsStore {
    /// Cumulative-average rates since the server started, as /api/status
    /// reports them.
    nonisolated static func averageRates(
        from stats: MenubarStatsPoller.Stats?
    ) -> MetricRates? {
        guard let stats else {
            return nil
        }
        return MetricRates(
            promptTps: stats.avgPrefillTps,
            generationTps: stats.avgGenerationTps
        )
    }
}
