import SwiftUI

@MainActor
@Observable
final class StatusScreenVM {
    var stats: StatsDTO?
    var lastError: String?
    var metrics = SystemMetricsPoller()

    @ObservationIgnored
    private weak var client: BRClient?
    @ObservationIgnored
    private var pollTask: Task<Void, Never>?

    var systemSubtitle: String {
        var arch = String(localized: "status.arch.apple_silicon",
                          defaultValue: "Apple Silicon",
                          comment: "Architecture label shown in the System section subtitle for Apple Silicon Macs")
        #if arch(x86_64)
        arch = String(localized: "status.arch.intel",
                      defaultValue: "Intel",
                      comment: "Architecture label shown in the System section subtitle for Intel Macs")
        #endif
        let os = ProcessInfo.processInfo.operatingSystemVersion
        return String(localized: "status.system.subtitle",
                      defaultValue: "\(arch) · macOS \(os.majorVersion).\(os.minorVersion)",
                      comment: "Subtitle of the System section showing CPU architecture and macOS version; placeholders are the architecture string and macOS major.minor numbers")
    }

    var versionText: String {
        let v = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "0.0.0"
        let b = Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "—"
        return String(localized: "status.version.text",
                      defaultValue: "\(v) · build \(b)",
                      comment: "Version row value combining marketing version and build number; placeholders are the version string and build string")
    }

    var uptimeText: String {
        guard let s = stats?.uptimeSeconds else { return "—" }
        return formatUptime(s)
    }

    /// `cache_efficiency` arrives as a 0–1 ratio of prompt tokens served
    /// from cache; the tile shows it as a percentage.
    nonisolated static func cacheEfficiencyText(_ ratio: Double) -> String {
        String(format: "%.1f%%", min(1, max(0, ratio)) * 100)
    }

    /// Loaded model weights as a fraction of the budget for them, for the
    /// Model Memory bar. Zero when the server reports no budget.
    nonisolated static func modelMemoryProgress(_ memory: StatsDTO.MemoryDTO?) -> Double {
        guard let memory, memory.budgetBytes > 0 else { return 0 }
        return min(1, max(0, Double(memory.residentBytes) / Double(memory.budgetBytes)))
    }

    /// "17.3 / 48.0 GB" in binary units, matching the System RAM row beside
    /// it; an em dash when the server sent no memory block.
    nonisolated static func modelMemoryText(_ memory: StatsDTO.MemoryDTO?) -> String {
        guard let memory else { return "—" }
        let used = SystemMetricsPoller.formatBytesAsGiB(UInt64(max(0, memory.residentBytes)))
        let budget = SystemMetricsPoller.formatBytesAsGiB(UInt64(max(0, memory.budgetBytes)))
        return "\(used) / \(budget) GB"
    }

    func start(client: BRClient) async {
        self.client = client
        metrics.start()
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                await self.tick()
                try? await Task.sleep(for: .seconds(5))
            }
        }
    }

    func stop() {
        pollTask?.cancel()
        pollTask = nil
        metrics.stop()
    }

    private func tick() async {
        guard let client else { return }
        do {
            self.stats = try await client.getStats()
            self.lastError = nil
        } catch {
            self.lastError = error.brDescription
        }
    }

    /// Reset the server's counters. Refreshes the tile values immediately
    /// afterwards so the user sees the zeroed state without waiting for the
    /// next poll.
    func clearStats() async {
        guard let client else { return }
        do {
            try await client.clearStats()
            await tick()
        } catch {
            self.lastError = error.brDescription
        }
    }

    private func formatUptime(_ seconds: Double) -> String {
        let total = Int(seconds)
        let d = total / 86400
        let h = (total % 86400) / 3600
        let m = (total % 3600) / 60
        let s = total % 60
        if d > 0 { return "\(d)d \(h)h \(m)m" }
        if h > 0 { return "\(h)h \(m)m" }
        if m > 0 { return "\(m)m \(s)s" }
        return "\(s)s"
    }

}
