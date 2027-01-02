import SwiftUI

/// Builds the `br launch <agent>` commands the Integrations screen offers to
/// copy. Nothing here is saved: the server keeps no integration settings, so
/// the model choice lives only in the command text.
@MainActor
@Observable
final class IntegrationsScreenVM {
    /// The agents `br launch` knows (python/bigrabbit/agents.py, AGENTS).
    enum Agent: String, CaseIterable, Sendable {
        case claude, codex, opencode
    }

    /// The address `br launch` assumes when `--server` is not given.
    nonisolated static let defaultHost = "127.0.0.1"
    nonisolated static let defaultPort = 1919

    /// Model id passed as `--model`. Empty = leave the flag out, and
    /// `br launch` uses the first model the server lists.
    var selectedModel: String = ""
    private(set) var availableModels: [String] = []
    var lastError: String?

    /// The app's configured connectable host and port.
    private(set) var serverHost: String = IntegrationsScreenVM.defaultHost
    private(set) var serverPort: Int = IntegrationsScreenVM.defaultPort
    private(set) var serverApiKey: String?

    /// Popup options: "Server default" first, then every model id.
    var modelOptions: [(String, String)] {
        var out: [(String, String)] = [
            ("", String(localized: "integrations.model.server_default",
                        defaultValue: "Server default",
                        comment: "First option of the Integrations model picker: no --model flag, the server's first model is used"))
        ]
        for id in availableModels {
            out.append((id, id))
        }
        return out
    }

    func command(for agent: Agent) -> String {
        Self.launchCommand(agent: agent, host: serverHost, port: serverPort, model: selectedModel)
    }

    /// Environment that runs the real `claude` binary against the local
    /// server without `br launch`. Mirrors `_claude` in agents.py: the token
    /// is the literal `br` (the server checks none), every model tier names
    /// the one model, and cloud keys are dropped so the session cannot go to
    /// the cloud silently.
    var claudeEnvRecipe: String {
        Self.claudeEnvRecipe(
            host: serverHost,
            port: serverPort,
            model: selectedModel.isEmpty ? (availableModels.first ?? "") : selectedModel,
            apiKey: serverApiKey
        )
    }

    func setEndpoint(host: String, port: Int, apiKey: String? = nil) {
        serverHost = host
        serverPort = port
        serverApiKey = apiKey
    }

    func load(client: BRClient) async {
        do {
            let models = try await client.listModels().models
            self.availableModels = models.filter { $0.virtual != true }.map(\.id)
            if !availableModels.contains(selectedModel) {
                selectedModel = ""
            }
            self.lastError = nil
        } catch {
            self.lastError = error.brDescription
        }
    }

    // MARK: - Command builders (pure)

    /// `br launch <agent>`, with `--server` only when the server is not at
    /// the CLI's default address and `--model` only when one is chosen.
    nonisolated static func launchCommand(
        agent: Agent, host: String, port: Int, model: String
    ) -> String {
        var parts = ["br", "launch", agent.rawValue]
        if host != defaultHost || port != defaultPort {
            parts += ["--server", serverOrigin(host: host, port: port)]
        }
        if !model.isEmpty {
            parts += ["--model", shellQuote(model)]
        }
        return parts.joined(separator: " ")
    }

    nonisolated static func claudeEnvRecipe(host: String, port: Int, model: String,
                                            apiKey: String? = nil) -> String {
        let model = model.isEmpty ? "MODEL_ID" : model
        var parts = ["env", "-u", "ANTHROPIC_API_KEY", "-u", "ANTHROPIC_OAUTH_TOKEN"]
        parts.append("ANTHROPIC_BASE_URL=\(shellQuote(serverOrigin(host: host, port: port)))")
        // The server's key when it asks for one; otherwise any token will do.
        let token = apiKey.flatMap { $0.isEmpty ? nil : $0 } ?? "br"
        parts.append("ANTHROPIC_AUTH_TOKEN=\(shellQuote(token))")
        for name in ["ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL",
                     "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL",
                     "CLAUDE_CODE_SUBAGENT_MODEL"] {
            parts.append("\(name)=\(shellQuote(model))")
        }
        parts.append("CLAUDE_CODE_ATTRIBUTION_HEADER=0")
        parts.append("claude")
        return parts.joined(separator: " ")
    }

    /// `http://host:port`, with an IPv6 host in brackets.
    nonisolated static func serverOrigin(host: String, port: Int) -> String {
        AppConfig.httpURL(host: host, port: port)?.absoluteString ?? "http://\(host):\(port)"
    }

    /// Leaves plain words alone and single-quotes anything else, so the
    /// command can be pasted into bash or zsh as it is.
    nonisolated static func shellQuote(_ value: String) -> String {
        let safe = CharacterSet(charactersIn:
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789@%+=:,./_-")
        if !value.isEmpty, value.unicodeScalars.allSatisfy(safe.contains) {
            return value
        }
        return "'" + value.replacingOccurrences(of: "'", with: "'\"'\"'") + "'"
    }
}
