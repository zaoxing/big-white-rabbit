import SwiftUI

@MainActor
@Observable
final class ThroughputBenchScreenVM {
    // Form state — defaults mirror the HTML admin panel's pre-ticked options.
    var selectedModelId: String = ""
    var promptLengths: Set<Int> = [4096, 16384]
    var genLength: String = "128"
    var batchSizes: Set<Int> = [2, 4]
    var exportOpen: Bool = false

    // Server state
    private(set) var models: [ModelDTO] = []
    private(set) var device: DeviceInfoDTO?
    /// True from Run until the server reports a terminal status. Stays true
    /// through a cancel: the server stops only between tests, and until it
    /// has, a new run would be refused as "still running".
    private(set) var running: Bool = false
    /// Cancel was asked for and the server has not confirmed it yet.
    private(set) var cancelling: Bool = false
    private(set) var singleResults: [BenchResultDTO] = []
    private(set) var batchResults: [BenchResultDTO] = []
    private(set) var currentBenchId: String?
    var lastError: String?

    @ObservationIgnored
    private weak var client: BRClient?
    @ObservationIgnored
    private var pollTask: Task<Void, Never>?
    /// Consecutive failed polls. A server that restarted mid-run no longer
    /// knows the benchmark id, so the poll gives up rather than leaving the
    /// screen in "Running…" for good.
    @ObservationIgnored
    private var failedPolls: Int = 0
    private static let maxFailedPolls = 10

    // MARK: Derived

    var canRun: Bool {
        !selectedModelId.isEmpty
            && !running
            && !promptLengths.isEmpty
            && !batchSizes.isEmpty
            && (Int(genLength) ?? 0) > 0
    }

    /// Synthetic 1× baseline for the Batch Results table: the first single
    /// trial whose pp == 1024 (matches the JS admin panel's behaviour).
    var batchBaseline: BenchResultDTO? {
        singleResults.first(where: { $0.pp == 1024 })
            ?? singleResults.first
    }

    /// Monospaced two-table dump used by the Text export card.
    var exportText: String {
        var lines: [String] = []
        if !singleResults.isEmpty {
            lines.append("# Single request results")
            lines.append(
                ["Test", "TTFT(ms)", "TPOT(ms)", "ppTPS", "tgTPS",
                 "E2E(s)", "Throughput", "PeakMem"]
                    .joined(separator: "\t")
            )
            for r in singleResults {
                if let failure = r.failure {
                    lines.append("pp \(r.pp ?? 0) / tg \(r.tg ?? 0)\tfailed: \(failure)")
                    continue
                }
                lines.append([
                    "pp \(r.pp ?? 0) / tg \(r.tg ?? 0)",
                    format1(r.ttftMs),
                    format1(r.tpotMs),
                    format1(r.processingTps),
                    format1(r.genTps),
                    format1(r.e2eLatencyS),
                    format1(r.totalThroughput),
                    formatPeakMem(r.peakMemoryBytes),
                ].joined(separator: "\t"))
            }
            lines.append("")
        }
        if !batchResults.isEmpty {
            lines.append("# Batch results")
            lines.append(
                ["Batch", "tgTPS", "ppTPS", "avgTTFT(ms)", "E2E(s)", "Speedup"]
                    .joined(separator: "\t")
            )
            let baselineTps = batchBaseline?.genTps ?? 0
            if let baseline = batchBaseline {
                lines.append([
                    "1x baseline",
                    format1(baseline.genTps),
                    format1(baseline.processingTps),
                    format1(baseline.ttftMs),
                    format1(baseline.e2eLatencyS),
                    "1.00x",
                ].joined(separator: "\t"))
            }
            for r in batchResults {
                if let failure = r.failure {
                    lines.append("\(r.batchSize ?? 0)x\tfailed: \(failure)")
                    continue
                }
                let speedup: String = {
                    guard baselineTps > 0, let tg = r.tgTps else { return "—" }
                    return String(format: "%.2fx", tg / baselineTps)
                }()
                lines.append([
                    "\(r.batchSize ?? 0)x",
                    format1(r.tgTps),
                    format1(r.ppTps),
                    format1(r.avgTtftMs),
                    format1(r.e2eLatencyS),
                    speedup,
                ].joined(separator: "\t"))
            }
        }
        return lines.isEmpty ? "No results yet." : lines.joined(separator: "\n")
    }

    // MARK: Lifecycle

    /// Idempotent: called every time the screen appears. Refreshes the
    /// model + device lists (cheap, ~ms) but never touches the
    /// running-bench state, results table, or poll task. If the user
    /// navigated away during a run, the same poll task is still alive
    /// updating these observable properties — coming back just
    /// re-subscribes via SwiftUI's diffing.
    func start(client: BRClient) async {
        self.client = client
        await loadModels()
        await loadDevice()
    }

    /// Manually tear down the poll task. Not wired to the screen's
    /// `.onDisappear` — the bench survives screen unloads. Kept around
    /// for future "logout / disconnect" flows where the long-lived VM
    /// needs to be reset.
    func stop() {
        pollTask?.cancel()
        pollTask = nil
    }

    // MARK: Loaders

    private func loadModels() async {
        guard let client else { return }
        do {
            let resp = try await client.listModels()
            self.models = resp.models
        } catch {
            // Surface so the user can recover; polling does not depend on this.
            self.lastError = error.brDescription
        }
    }

    private func loadDevice() async {
        guard let client else { return }
        do {
            self.device = try await client.getDeviceInfo()
        } catch {
            // Device chip is a "nice to have" — hide silently on failure
            // so a missing /api/device-info doesn't block running the bench.
            self.device = nil
        }
    }

    // MARK: Actions

    func runBenchmark(client: BRClient) {
        guard canRun else { return }
        let body = BenchStartRequest(
            modelId: selectedModelId,
            promptLengths: promptLengths.sorted(),
            generationLength: Int(genLength) ?? 128,
            batchSizes: batchSizes.sorted()
        )
        // Wipe the previous run's tables so a new run doesn't accumulate
        // across unrelated configurations.
        singleResults = []
        batchResults = []
        lastError = nil
        currentBenchId = nil
        cancelling = false
        running = true

        Task { [weak self] in
            do {
                let resp = try await client.startThroughputBench(body)
                guard let self else { return }
                self.markStarted(benchId: resp.benchId)
                // Cancel was pressed before the server had answered with an
                // id; it can be honoured now.
                if self.cancelling { await self.requestCancel(client: client) }
                self.pollResults(client: client)
            } catch {
                guard let self else { return }
                self.finish()
                self.lastError = error.brDescription
            }
        }
    }

    /// Ask the server to stop. The UI stays in "cancelling" until `/results`
    /// reports a terminal status: the server finishes the test in hand
    /// first, and would refuse a new run until then.
    func cancelBenchmark(client: BRClient) {
        guard running, !cancelling else { return }
        markCancelling()
        // No id yet means the start request is still in flight; its
        // completion handler sends the cancel.
        guard currentBenchId != nil else { return }
        Task { [weak self] in await self?.requestCancel(client: client) }
    }

    private func requestCancel(client: BRClient) async {
        guard let benchId = currentBenchId else { return }
        do {
            _ = try await client.cancelBench(benchId: benchId)
        } catch {
            // The request did not reach the server, so nothing is stopping;
            // let the user try again.
            self.cancelling = false
            self.lastError = error.brDescription
        }
    }

    // MARK: Run state

    func markStarted(benchId: String) {
        currentBenchId = benchId
        running = true
        failedPolls = 0
    }

    func markCancelling() {
        cancelling = true
    }

    private func finish() {
        running = false
        cancelling = false
    }

    /// Fold one `/results` poll into the screen state. Returns true when the
    /// run has reached a terminal status and polling should stop.
    @discardableResult
    func absorb(_ resp: BenchResultsResponse) -> Bool {
        absorb(results: resp.results)
        if let err = resp.error, !err.isEmpty {
            lastError = err
        }
        guard Self.isTerminal(status: resp.status) else { return false }
        finish()
        return true
    }

    /// The server's run states are running | completed | cancelled | failed.
    nonisolated static func isTerminal(status: String) -> Bool {
        ["completed", "cancelled", "failed"].contains(status.lowercased())
    }

    // MARK: Polling

    /// 1 Hz poll of GET /api/bench/{id}/results until the run is terminal.
    /// Server returns the full `results` array — we append-dedupe per call
    /// so the in-progress tables don't flicker as new rows arrive.
    private func pollResults(client: BRClient) {
        pollTask?.cancel()
        guard let benchId = currentBenchId else { return }
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                do {
                    let resp = try await client.getBenchResults(benchId: benchId)
                    if Task.isCancelled { return }
                    self.failedPolls = 0
                    if self.absorb(resp) { return }
                } catch {
                    if Task.isCancelled { return }
                    // Transient failures (dropped socket) shouldn't kill the
                    // poll, but a server that keeps failing has lost the run.
                    self.lastError = error.brDescription
                    self.failedPolls += 1
                    if self.failedPolls >= Self.maxFailedPolls {
                        self.finish()
                        return
                    }
                }
                try? await Task.sleep(for: .seconds(1))
            }
        }
    }

    /// Split the server's flat `results` array into single / batch buckets
    /// and merge against what we already have. Dedupe key:
    ///   • single  → "single::pp::tg"
    ///   • batch   → "batch::batchSize"
    /// Mirrors the JS panel: rows are unique per (testType, key).
    private func absorb(results: [BenchResultDTO]) {
        var singles: [BenchResultDTO] = []
        var batches: [BenchResultDTO] = []
        var seen = Set<String>()
        for r in results {
            switch r.testType {
            case "single":
                let key = "single::\(r.pp ?? 0)::\(r.tg ?? 0)"
                if seen.insert(key).inserted { singles.append(r) }
            case "batch":
                let key = "batch::\(r.batchSize ?? 0)"
                if seen.insert(key).inserted { batches.append(r) }
            default:
                continue
            }
        }
        // Sort for stable presentation regardless of arrival order.
        self.singleResults = singles.sorted { ($0.pp ?? 0, $0.tg ?? 0) < ($1.pp ?? 0, $1.tg ?? 0) }
        self.batchResults = batches.sorted { ($0.batchSize ?? 0) < ($1.batchSize ?? 0) }
    }

    private func format1(_ value: Double?) -> String {
        guard let v = value else { return "—" }
        return String(format: "%.1f", v)
    }

    private func formatPeakMem(_ bytes: Int64?) -> String {
        guard let b = bytes, b > 0 else { return "—" }
        return formatBytes(b)
    }

}
