import SwiftUI

/// Backs the Server screen.
///
/// Almost everything here is LAUNCH configuration: the server process takes
/// its host, port, model directory and startup model from argv, which
/// `ServerProcess.start()` builds from `<basePath>/settings.json`. So those
/// values are read from `AppConfig` (the app's view of that file) and written
/// back to it, followed by a restart where one is needed. The only setting a
/// running server applies over HTTP is the log level.
@MainActor
@Observable
final class ServerScreenVM {
    var host: String = "127.0.0.1"
    var portText: String = "1919"
    var logLevel: String = "info"
    var autoStartOnLaunch: Bool = true
    /// Model id to warm during server startup; empty means load lazily.
    /// Launch configuration, not a runtime setting -- it is an argv flag on
    /// the server process, so a change takes effect on the next start.
    var preloadModel: String = ""
    /// Ids offered by the picker, refreshed from /admin/api/models. Always
    /// includes whatever is currently selected, even if the server cannot
    /// see it any more, so a stale selection is visible rather than
    /// silently reset to "none".
    private(set) var availableModels: [String] = []

    var basePathText: String = AppConfig.defaultBasePath()
    /// The one model directory the server is started with (`--model-dir`).
    var modelDirText: String = ""
    /// The API key field. Empty means the server asks for none.
    var apiKeyText: String = ""
    var showsApiKey: Bool = false
    var lastError: String?
    private(set) var isMovingBasePath: Bool = false

    /// Last applied (effective) values used to build endpoint URLs. Distinct
    /// from `host`/`portText` so the URLs don't flicker mid-edit.
    var effectiveHost: String = "127.0.0.1"
    var effectivePort: Int = 1919
    var appliedBindAddress: String = "127.0.0.1"

    /// What the Apply-managed text fields were last filled with from
    /// `AppConfig`. A field still showing its synced value has no pending
    /// edit, so a config change may overwrite it; one that differs is a
    /// draft and is left alone.
    @ObservationIgnored private var syncedPortText: String?
    @ObservationIgnored private var syncedBasePath: String?
    @ObservationIgnored private var syncedModelDir: String?
    @ObservationIgnored private var syncedApiKey: String?

    @ObservationIgnored
    private weak var client: BRClient?

    /// Fetch the one value only the running server knows: its log level.
    /// A failure is not surfaced -- a stopped server already shows its state
    /// in the hero card, and nothing else on this screen needs the request.
    func load(client: BRClient) async {
        self.client = client
        if let dto = try? await client.getGlobalSettings() {
            self.logLevel = canonicalize(level: dto.server.logLevel)
        }
    }

    /// Mirror the saved launch configuration into the controls.
    func applyConfig(_ config: AppConfig) {
        // An in-flight Listen Address change shows the new selection until
        // `saveHost` settles; the stop/start it triggers republishes the old
        // address in between and must not bounce the popup back.
        if host == appliedBindAddress {
            host = config.bindAddress
        }
        appliedBindAddress = config.bindAddress
        effectiveHost = config.host
        effectivePort = config.port
        autoStartOnLaunch = config.autoStartOnLaunch
        preloadModel = config.preloadModel ?? ""

        let port = String(config.port)
        if syncedPortText == nil || portText == syncedPortText { portText = port }
        syncedPortText = port

        if syncedBasePath == nil || basePathText == syncedBasePath {
            basePathText = config.basePath
        }
        syncedBasePath = config.basePath

        let dir = config.effectiveModelDirs.first ?? config.modelDir
        if syncedModelDir == nil || modelDirText == syncedModelDir { modelDirText = dir }
        syncedModelDir = dir

        let key = config.apiKey ?? ""
        if syncedApiKey == nil || apiKeyText == syncedApiKey { apiKeyText = key }
        syncedApiKey = key
    }

    // MARK: - API key

    nonisolated static let apiKeyMinLength = 8

    /// nil when `key` can be saved: empty (no key) or long enough with no spaces.
    /// The server refuses to start on anything else (server/auth.py).
    nonisolated static func apiKeyProblem(_ key: String) -> String? {
        if key.isEmpty { return nil }
        if key.count < apiKeyMinLength || key.contains(where: { $0.isWhitespace || $0.isNewline }) {
            return String(localized: "server.api_key.invalid",
                          defaultValue: "An API key is at least 8 characters with no spaces.",
                          comment: "Error when the API key field holds a key the server would refuse")
        }
        return nil
    }

    /// 32 characters from the system's random source, URL-safe.
    nonisolated static func generatedApiKey() -> String {
        var bytes = [UInt8](repeating: 0, count: 24)
        _ = SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes)
        return Data(bytes).base64EncodedString()
            .replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_")
    }

    func generateApiKey() {
        apiKeyText = Self.generatedApiKey()
        showsApiKey = true
    }

    func hasPendingApiKey(services: AppServices) -> Bool {
        apiKeyText != (services.config.apiKey ?? "")
    }

    /// Anyone on the network can reach the server and it asks for no key.
    func isOpenToNetwork(services: AppServices) -> Bool {
        !["127.0.0.1", "localhost", "::1"].contains(services.config.bindAddress)
            && (services.config.apiKey ?? "").isEmpty
    }

    /// Save the key and restart the server, which reads it when it starts.
    func applyApiKey(services: AppServices) {
        let key = apiKeyText
        if let problem = Self.apiKeyProblem(key) {
            lastError = problem
            return
        }
        var updated = services.config
        updated.apiKey = key.isEmpty ? nil : key
        do {
            try updated.save()
            services.updateConfig(updated)
            lastError = nil
        } catch {
            lastError = error.brDescription
            return
        }
        guard services.serverState.isRunningLike else { return }
        Task {
            do {
                try await services.restartServer()
                self.lastError = nil
            } catch {
                self.lastError = error.brDescription
            }
        }
    }

    // MARK: - Apply orchestrator

    /// Apply-button gate: true when Port, Base Path or Model Directory
    /// differs from the saved configuration. Listen Address, Log Level and
    /// the startup rows apply the moment they change and are not part of it.
    func hasPendingServerChanges(services: AppServices) -> Bool {
        if portText.trimmingCharacters(in: .whitespaces) != String(services.config.port) {
            return true
        }
        return hasPendingStorageChanges(services: services)
    }

    /// Page-wide Apply for Port, Base Path and Model Directory. Validates
    /// everything first (no partial apply), then takes one of two routes:
    /// a storage change goes through `applyStorageChanges`, which carries a
    /// bundled port into its single restart; a port-only change goes through
    /// `applyServerEndpoint`. Both save to settings.json, which is where
    /// `ServerProcess.start()` reads the launch configuration from.
    func applyServerSettings(services: AppServices) {
        let trimmedPort = portText.trimmingCharacters(in: .whitespaces)
        var nextPort: Int? = nil
        if trimmedPort != String(services.config.port) {
            guard let p = Int(trimmedPort), (1...65535).contains(p) else {
                self.lastError = Self.portInvalidMessage
                return
            }
            nextPort = p
        }

        let diff = storageDiff(services: services)
        if diff.baseEmpty {
            self.lastError = String(localized: "server.error.base_path_empty",
                                    defaultValue: "Base path cannot be empty.",
                                    comment: "Server screen error when Base Path is empty on Apply")
            return
        }
        if diff.modelDirChanged && diff.normalizedModelDir.isEmpty {
            self.lastError = String(localized: "server.error.model_dir_empty",
                                    defaultValue: "A model directory is required.",
                                    comment: "Server screen error when the model directory field is empty on Apply")
            return
        }

        if nextPort == nil && !diff.hasChanges {
            self.lastError = String(localized: "server.error.nothing_to_apply",
                                    defaultValue: "Nothing to apply — every field matches the current config.",
                                    comment: "Server screen error when Apply is tapped with no pending changes")
            return
        }

        if diff.baseChanged { isMovingBasePath = true }
        Task {
            defer { self.isMovingBasePath = false }
            do {
                if diff.hasChanges {
                    let oldBase = services.config.basePath
                    // A model directory typed against the old base path
                    // moves with it, the same way the files do.
                    let modelDirs: [String]? = diff.modelDirChanged
                        ? [diff.baseChanged
                            ? AppServices.relocate(path: diff.normalizedModelDir,
                                                   oldBase: oldBase,
                                                   newBase: diff.normalizedBase)
                            : diff.normalizedModelDir]
                        : nil
                    try await services.applyStorageChanges(
                        basePath: diff.baseChanged ? diff.normalizedBase : nil,
                        modelDirs: modelDirs,
                        port: nextPort
                    )
                } else if let nextPort {
                    try await services.applyServerEndpoint(port: nextPort)
                }
                // The applied values are now the saved ones; show them in
                // their normalized form and drop the drafts.
                self.syncedPortText = nil
                self.syncedBasePath = nil
                self.syncedModelDir = nil
                self.applyConfig(services.config)
                self.lastError = nil
            } catch {
                self.lastError = error.brDescription
            }
        }
    }

    func browseModelDirectory() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.prompt = String(localized: "server.model_dirs.browse.prompt",
                              defaultValue: "Select",
                              comment: "NSOpenPanel button label for choosing a model directory")
        panel.message = String(localized: "server.model_dirs.browse.message",
                               defaultValue: "Choose a directory containing MLX model folders.",
                               comment: "NSOpenPanel message for choosing a model directory")
        if panel.runModal() == .OK, let url = panel.url {
            modelDirText = url.path
        }
    }

    private static func normalizedPath(_ path: String) -> String {
        let trimmed = path.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        return ((trimmed as NSString).expandingTildeInPath as NSString).standardizingPath
    }

    private static var portInvalidMessage: String {
        String(localized: "server.error.port_invalid",
               defaultValue: "Port must be a number between 1 and 65535.",
               comment: "Server screen error when port value is out of valid range")
    }

    /// Listen Address applies at once: saved to settings.json, then the
    /// server is restarted on the new address (or left stopped if it was).
    func saveHost(services: AppServices) {
        let next = host
        Task {
            do {
                try await services.applyServerEndpoint(host: next)
                self.appliedBindAddress = next
                self.effectiveHost = AppConfig.connectableHost(for: next)
                self.lastError = nil
            } catch {
                self.lastError = error.brDescription
                // Show what is actually configured, not the failed choice.
                self.appliedBindAddress = services.config.bindAddress
                self.host = services.config.bindAddress
            }
        }
    }

    /// True when either Storage text field differs from the current config.
    func hasPendingStorageChanges(services: AppServices) -> Bool {
        storageDiff(services: services).hasChanges
    }

    /// Storage drafts compared with the saved configuration, after tilde
    /// expansion and path normalization, so a trailing slash or stray
    /// whitespace does not count as an edit and bounce the server.
    struct StorageDiff: Equatable {
        let normalizedBase: String
        let normalizedModelDir: String
        let baseChanged: Bool
        let modelDirChanged: Bool
        /// The Base Path field was cleared. Not a change that can be
        /// applied, so it is reported separately for Apply to reject.
        let baseEmpty: Bool
        var hasChanges: Bool { baseChanged || modelDirChanged }
    }

    func storageDiff(services: AppServices) -> StorageDiff {
        let normalizedBase = Self.normalizedPath(basePathText)
        let currentBase = Self.normalizedPath(services.config.basePath)
        let baseChanged = !normalizedBase.isEmpty && normalizedBase != currentBase

        // Only the first saved directory reaches the server, so that is the
        // one the field edits and is compared against.
        let normalizedDir = Self.normalizedPath(modelDirText)
        let currentDir = Self.normalizedPath(
            services.config.effectiveModelDirs.first ?? services.config.modelDir
        )

        return StorageDiff(
            normalizedBase: normalizedBase,
            normalizedModelDir: normalizedDir,
            baseChanged: baseChanged,
            modelDirChanged: normalizedDir != currentDir,
            baseEmpty: normalizedBase.isEmpty
        )
    }

    /// Restart wired to the hero button. Folds a pending Port edit into the
    /// restart so the user can click either Apply or Restart.
    func restart(services: AppServices) {
        let trimmedPort = portText.trimmingCharacters(in: .whitespaces)
        guard let port = Int(trimmedPort), (1...65535).contains(port) else {
            self.lastError = Self.portInvalidMessage
            return
        }
        Task {
            do {
                if port != services.config.port {
                    try await services.applyServerEndpoint(port: port)
                } else {
                    try await services.restartServer()
                }
                self.lastError = nil
            } catch {
                self.lastError = error.brDescription
            }
        }
    }

    /// The one setting a running server applies over HTTP. It is not part
    /// of the launch configuration, so it lasts until the server restarts.
    func saveLogLevel() {
        let level = logLevel
        Task {
            guard let client else { return }
            do {
                _ = try await client.updateGlobalSettings(GlobalSettingsPatch(logLevel: level))
                self.lastError = nil
            } catch {
                self.lastError = error.brDescription
            }
        }
    }

    /// An app preference, read by the app at launch from settings.json; the
    /// server has no part in it, so it is saved the same way in every state.
    func saveAutoStartOnLaunch(services: AppServices) {
        do {
            try services.setAutoStartOnLaunch(autoStartOnLaunch)
            self.lastError = nil
        } catch {
            self.lastError = error.brDescription
            self.autoStartOnLaunch = services.config.autoStartOnLaunch
        }
    }

    /// Persist the startup model. Local only: `--preload` is an argument to
    /// the server process, so there is nothing for a running server to
    /// apply and no patch to POST -- it lands in settings.json and
    /// ServerProcess.start() reads it on the next start.
    func savePreloadModel(services: AppServices) {
        let selection = preloadModel.trimmingCharacters(in: .whitespaces)
        var updated = services.config
        updated.preloadModel = selection.isEmpty ? nil : selection
        do {
            try updated.save()
            services.updateConfig(updated)
            self.lastError = nil
        } catch {
            self.lastError = error.brDescription
        }
    }

    /// Refresh the picker's options. A failure is not surfaced: the list is
    /// an affordance, and an unreachable server already shows its own state
    /// everywhere else on this screen.
    func refreshAvailableModels(client: BRClient?) async {
        guard let client else { return }
        var ids: [String] = (try? await client.listModels())?.models.map(\.id) ?? []
        let current = preloadModel.trimmingCharacters(in: .whitespaces)
        if !current.isEmpty && !ids.contains(current) { ids.append(current) }
        self.availableModels = ids
    }

    /// Build a `Binding` that calls `save` after the value changes. Used for
    /// Popups that have no `onSubmit` hook.
    func bind<T: Equatable>(
        _ binding: Binding<T>,
        save: @escaping () -> Void
    ) -> Binding<T> {
        Binding(
            get: { binding.wrappedValue },
            set: { newValue in
                let changed = binding.wrappedValue != newValue
                binding.wrappedValue = newValue
                if changed { save() }
            }
        )
    }

    private func canonicalize(level raw: String) -> String {
        switch raw.lowercased() {
        case "warn":   return "warning"
        default:       return raw.lowercased()
        }
    }
}
