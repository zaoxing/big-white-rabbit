import SwiftUI

@MainActor
@Observable
final class LogsScreenVM {
    var lines: Int = 100
    var logText: String = ""
    var lastError: String?
    private(set) var isLoading: Bool = false
    private(set) var totalLines: Int = 0
    private(set) var refreshKey: Int = 0

    @ObservationIgnored
    private weak var client: BRClient?
    @ObservationIgnored
    private var pollTask: Task<Void, Never>?

    var subtitle: String {
        guard !logText.isEmpty else { return "" }
        return String(localized: "logs.subtitle.line_count",
                      defaultValue: "Lines: \(totalLines)",
                      comment: "Section header subtitle on the Logs screen; placeholder is the total number of log lines")
    }

    func start(client: BRClient) async {
        self.client = client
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
    }

    func reload() async {
        await tick()
    }

    func bumpRefreshKey() {
        refreshKey &+= 1
    }

    func copyToPasteboard() {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(logText, forType: .string)
    }

    private func tick() async {
        guard let client else { return }
        isLoading = true
        defer { isLoading = false }

        do {
            let dto = try await client.getLogs(lines: lines)
            self.logText = dto.logs
            self.totalLines = dto.totalLines
            self.lastError = nil
        } catch {
            self.lastError = error.brDescription
        }
    }

}
