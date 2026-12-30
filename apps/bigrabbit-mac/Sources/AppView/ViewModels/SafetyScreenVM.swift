// Safety: request monitoring and tool-call review (SAFETY.md).
//
// Whether Safety runs is a LAUNCH option of the server (`--safety on`), so
// the switch is saved to settings.json and the server is restarted; there is
// nothing for a running server to apply. What the screen shows comes from
// GET /v1/safety/status.

import SwiftUI

@MainActor
@Observable
final class SafetyScreenVM {
    var enabled: Bool = false
    private(set) var status: SafetyStatusDTO?
    private(set) var isApplying: Bool = false
    var lastError: String?

    private var poll: Task<Void, Never>?

    func start(services: AppServices) {
        enabled = services.config.safetyEnabled
        poll?.cancel()
        poll = Task { [weak self] in
            while !Task.isCancelled {
                await self?.refresh(client: services.client)
                try? await Task.sleep(for: .seconds(3))
            }
        }
    }

    func stop() {
        poll?.cancel()
        poll = nil
    }

    func refresh(client: BRClient) async {
        do {
            status = try await client.getSafetyStatus()
            if !isApplying { lastError = nil }
        } catch {
            // The server is stopped or restarting: show the saved choice, no numbers.
            status = nil
        }
    }

    /// Save the choice and restart the server so it takes effect.
    func setEnabled(_ on: Bool, services: AppServices) {
        var updated = services.config
        updated.safetyEnabled = on
        do {
            try updated.save()
            services.updateConfig(updated)
            lastError = nil
        } catch {
            enabled = services.config.safetyEnabled
            lastError = error.brDescription
            return
        }
        guard services.serverState.isRunningLike else { return }
        isApplying = true
        Task { [weak self] in
            do {
                try await services.restartServer()
            } catch {
                self?.lastError = error.brDescription
            }
            self?.isApplying = false
        }
    }

    /// The server is running with a different choice than the saved one
    /// (it was changed while the server could not be restarted).
    var needsRestart: Bool {
        guard let status else { return false }
        return status.enabled != enabled && !isApplying
    }
}
