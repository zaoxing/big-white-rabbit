// Server screen. ServerHero shows live ServerProcess.State and drives
// Start / Stop / Restart through AppServices.
//
// Every row here is backed by something that takes effect. Listen Address,
// Port, the startup rows and Storage are launch configuration: they are
// saved to settings.json and applied by (re)starting the server process.
// Log Level is the one setting the running server applies over HTTP.

import SwiftUI
import AppKit

struct ServerScreen: View {
    @Environment(AppServices.self) private var services
    @State private var vm = ServerScreenVM()

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ServerHeroCard(vm: vm)

            SectionHeader(String(localized: "server.section.network",
                                  defaultValue: "Network",
                                  comment: "Section heading for the Network rows in Server screen"))
            ListGroup {
                Row(label: String(localized: "server.row.listen_address",
                                  defaultValue: "Listen Address",
                                  comment: "Row label for the listen-address picker in Server screen")) {
                    Popup(
                        selection: vm.bind($vm.host, save: { vm.saveHost(services: services) }),
                        width: .controlMedium,
                        options: [
                            ("127.0.0.1", String(localized: "server.host.local_only",
                                                  defaultValue: "127.0.0.1 (Local only)",
                                                  comment: "Listen-address popup option for loopback only")),
                            ("0.0.0.0", String(localized: "server.host.ipv4_only",
                                                defaultValue: "0.0.0.0 (IPv4 only)",
                                                comment: "Listen-address popup option for binding to IPv4 interfaces only")),
                            ("::", String(localized: "server.host.all_networks",
                                          defaultValue: "0.0.0.0 & :: (All Networks)",
                                          comment: "Listen-address popup option for binding to all interfaces; the IPv6 wildcard also accepts IPv4 (dual-stack)")),
                            ("localhost", String(localized: "server.host.localhost",
                                                  defaultValue: "localhost",
                                                  comment: "Listen-address popup option for localhost")),
                        ]
                    )
                }
                Row(
                    label: String(localized: "server.row.port",
                                  defaultValue: "Port",
                                  comment: "Row label for the server port field"),
                    sublabel: String(localized: "server.row.port.sub",
                                     defaultValue: "Default 1919. Server restarts on save.",
                                     comment: "Sublabel under the Port field"),
                    isLast: true
                ) {
                    TextInput(text: $vm.portText, mono: true, width: .controlNarrow)
                }
            }

            SectionHeader(
                String(localized: "server.section.access",
                       defaultValue: "Access",
                       comment: "Section heading for the API key row in Server screen"),
                subtitle: vm.isOpenToNetwork(services: services)
                    ? String(localized: "server.section.access.open_warning",
                             defaultValue: "This server listens beyond this Mac and asks for no key: anyone who can reach it can use and manage it.",
                             comment: "Warning under the Access heading when the server is reachable from the network with no API key")
                    : nil
            )
            ListGroup {
                Row(
                    label: String(localized: "server.row.api_key",
                                  defaultValue: "API Key",
                                  comment: "Row label for the API key field"),
                    sublabel: String(localized: "server.row.api_key.sub",
                                     defaultValue: "Clients send it as Authorization: Bearer or x-api-key. Leave empty to ask for none. Saving restarts the server.",
                                     comment: "Sublabel under the API key field"),
                    isLast: true
                ) {
                    HStack(spacing: 7) {
                        TextInput(text: $vm.apiKeyText, placeholder: String(localized: "server.api_key.placeholder",
                                                                          defaultValue: "No key",
                                                                          comment: "Placeholder in the empty API key field"),
                                  isSecure: !vm.showsApiKey, mono: true, width: .controlMedium)
                        Button { vm.showsApiKey.toggle() } label: {
                            Image(systemName: vm.showsApiKey ? "eye.slash" : "eye")
                        }
                        .buttonStyle(.br(.plain, size: .small))
                        .help(String(localized: "server.api_key.show.help", defaultValue: "Show or hide the key",
                                     comment: "Tooltip for the API key visibility toggle"))
                        Button { vm.generateApiKey() } label: { Image(systemName: "dice") }
                        .buttonStyle(.br(.plain, size: .small))
                        .help(String(localized: "server.api_key.generate.help", defaultValue: "Generate a random key",
                                     comment: "Tooltip for the API key generate button"))
                        Button {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(vm.apiKeyText, forType: .string)
                        } label: { Image(systemName: "doc.on.doc") }
                        .buttonStyle(.br(.plain, size: .small))
                        .disabled(vm.apiKeyText.isEmpty)
                        .help(String(localized: "server.api_key.copy.help", defaultValue: "Copy the key",
                                     comment: "Tooltip for the API key copy button"))
                        Button(String(localized: "server.api_key.save", defaultValue: "Save",
                                      comment: "Button that saves the API key and restarts the server")) {
                            vm.applyApiKey(services: services)
                        }
                        .buttonStyle(.br(.primary, size: .small))
                        .disabled(!vm.hasPendingApiKey(services: services))
                    }
                }
            }

            SectionHeader(String(localized: "server.section.endpoints",
                                  defaultValue: "API Endpoints",
                                  comment: "Section heading for the API endpoints list"))
            APIEndpointsList(host: vm.effectiveHost, port: vm.effectivePort)

            SectionHeader(String(localized: "server.section.startup",
                                  defaultValue: "Server Startup",
                                  comment: "Section heading for server startup behavior settings"))
            ListGroup {
                Row(
                    label: String(localized: "server.row.auto_start_on_launch",
                                  defaultValue: "Automatically start server on launch",
                                  comment: "Row label for automatically starting the managed server when the macOS app launches"),
                    sublabel: String(localized: "server.row.auto_start_on_launch.sub",
                                     defaultValue: "When disabled, the menu bar app opens without starting the server.",
                                     comment: "Sublabel explaining the auto-start on launch setting")
                ) {
                    RowSwitch(isOn: vm.bind($vm.autoStartOnLaunch, save: {
                        vm.saveAutoStartOnLaunch(services: services)
                    }))
                }

                Row(
                    label: String(localized: "server.row.preload_model",
                                  defaultValue: "Load model on start",
                                  comment: "Row label for the model warmed during server startup"),
                    sublabel: String(localized: "server.row.preload_model.sub",
                                     defaultValue: "Loads the weights while the server starts instead of during the first request. Applies the next time the server starts.",
                                     comment: "Sublabel explaining the startup model picker"),
                    isLast: true
                ) {
                    Popup(
                        selection: vm.bind($vm.preloadModel, save: {
                            vm.savePreloadModel(services: services)
                        }),
                        width: .controlMedium,
                        // "" first so the default reads as a deliberate
                        // choice rather than an empty selection.
                        options: [("", String(localized: "server.preload_model.none",
                                              defaultValue: "None (load on first request)",
                                              comment: "Startup model picker option for loading nothing"))]
                            + vm.availableModels.map { ($0, $0) }
                    )
                }
            }
            .task(id: vm.effectivePort) {
                await vm.refreshAvailableModels(client: services.client)
            }

            SectionHeader(String(localized: "server.section.logging",
                                  defaultValue: "Logging",
                                  comment: "Section heading for the Logging rows"))
            ListGroup {
                Row(label: String(localized: "server.row.log_level",
                                  defaultValue: "Log Level",
                                  comment: "Row label for the log level picker"),
                    sublabel: String(localized: "server.row.log_level.sub",
                                     defaultValue: "Applies to the running server and returns to the default when it restarts.",
                                     comment: "Sublabel explaining that the log level is not kept across server restarts"),
                    isLast: true) {
                    Popup(
                        selection: vm.bind($vm.logLevel, save: vm.saveLogLevel),
                        width: .controlCompact,
                        options: [
                            ("error",   String(localized: "server.log_level.error",
                                                defaultValue: "Error",
                                                comment: "Log level popup option")),
                            ("warning", String(localized: "server.log_level.warning",
                                                defaultValue: "Warning",
                                                comment: "Log level popup option")),
                            ("info",    String(localized: "server.log_level.info",
                                                defaultValue: "Info",
                                                comment: "Log level popup option")),
                            ("debug",   String(localized: "server.log_level.debug",
                                                defaultValue: "Debug",
                                                comment: "Log level popup option")),
                        ]
                    )
                }
            }

            SectionHeader(
                String(localized: "server.section.storage",
                       defaultValue: "Storage",
                       comment: "Section heading for storage rows in Server screen"),
                subtitle: String(localized: "server.section.storage.sub.models_settings",
                                 defaultValue: "Where models and settings live.",
                                 comment: "Subtitle for the Storage section in Server screen")
            )
            ListGroup {
                Row(
                    label: String(localized: "server.row.base_path",
                                  defaultValue: "Base Path",
                                  comment: "Row label for the Base Path text input"),
                    sublabel: String(localized: "server.row.base_path.sub",
                                     defaultValue: "BR_BASE_PATH. Files move and the server restarts when this changes.",
                                     comment: "Sublabel under the Base Path field")
                ) {
                    TextInput(text: $vm.basePathText, mono: true, width: .controlWide)
                }
                Row(
                    label: String(localized: "server.row.model_directory",
                                  defaultValue: "Model Directory",
                                  comment: "Row label for the model directory field"),
                    sublabel: String(localized: "server.row.model_directory.sub",
                                     defaultValue: "Scanned for local models and used as the download target. The server restarts when this changes.",
                                     comment: "Sublabel under the model directory field"),
                    isLast: true
                ) {
                    HStack(spacing: 7) {
                        TextInput(text: $vm.modelDirText, mono: true, width: .controlWide)
                        Button {
                            vm.browseModelDirectory()
                        } label: {
                            Image(systemName: "folder")
                        }
                        .buttonStyle(.br(.plain, size: .small))
                        .help(String(localized: "server.model_dirs.browse.help",
                                     defaultValue: "Choose folder",
                                     comment: "Tooltip for choosing a model directory"))
                    }
                }
            }

            FooterBar(
                hint: String(localized: "server.footer.hint.launch_config",
                             defaultValue: "Listen Address, Log Level and the startup options apply the moment you change them; a new Listen Address restarts the server. Port, Base Path and Model Directory commit when you click Apply, which also restarts the server.",
                             comment: "Hint footer text under the Server screen explaining which controls apply immediately vs. via the Apply button"),
                error: vm.lastError
            ) {
                Button(String(localized: "server.button.apply",
                              defaultValue: "Apply",
                              comment: "Button to apply pending server settings: port and storage")) {
                    vm.applyServerSettings(services: services)
                }
                    .buttonStyle(.br(.primary))
                    .disabled(!vm.hasPendingServerChanges(services: services)
                              || vm.isMovingBasePath)
            }
        }
        .task {
            // services.config is already populated by AppDelegate before this
            // view is mounted, so .onChange never fires for the initial value —
            // mirror it explicitly on first appearance.
            vm.applyConfig(services.config)
            await vm.load(client: services.client)
        }
        .onChange(of: services.config) { _, _ in
            vm.applyConfig(services.config)
        }
        .onChange(of: services.serverState) { _, _ in
            // A restarted server is back on its default log level; reload
            // so the picker shows what is in effect.
            Task { await vm.load(client: services.client) }
        }
    }
}

// MARK: - Server hero

/// Hero card shared between the Server and Status screens (br-screens.jsx
/// uses the same component on both, lines 75 and 833). When a `vm` is wired
/// in (Server screen), the Restart button folds any pending port/host edits
/// into the restart. On the Status screen there is no such VM, so it just
/// asks AppServices to bounce the cached endpoint.
struct ServerHeroCard: View {
    var vm: ServerScreenVM? = nil

    @Environment(AppServices.self) private var services
    @Environment(\.brTheme) private var theme

    var body: some View {
        HStack(spacing: 16) {
            // App logo — `AppLogo` asset ships the rounded br mark (same
            // artwork as the README's hero icon, light/dark variants).
            // Replaces the previous gradient squircle + "oM" placeholder
            // so the hero card on Server / Status reads as BigRabbit rather
            // than a generic Apple-style server icon.
            Image("AppLogo")
                .resizable()
                .interpolation(.high)
                .frame(width: 52, height: 52)
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 10) {
                    Text(title)
                        .font(.brText(18, weight: .semibold))
                        .foregroundStyle(theme.text)
                    StatusPill(status: pillStatus)
                }
                Text(subtitle)
                    .font(.brText(11.5))
                    .foregroundStyle(theme.textSecondary)
            }
            Spacer(minLength: 12)
            buttons
        }
        .padding(18)
        // Hero card surface follows the grouped Settings style. Status is
        // carried by the pill/actions, not by a colored background wash.
        .background(heroBackground)
        .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
        .padding(.horizontal, 14)
        .padding(.bottom, 14)
    }

    @ViewBuilder
    private var buttons: some View {
        switch services.serverState {
        case .running, .unresponsive:
            HStack(spacing: 6) {
                Button {
                    // Pick up any pending edits in Listen Address / Port that
                    // weren't committed via Enter/blur, so this button is a
                    // single "apply + restart" affordance rather than only
                    // restarting on the cached endpoint. When the hero is
                    // mounted without a VM (Status screen) we simply bounce.
                    if let vm {
                        vm.restart(services: services)
                    } else {
                        Task { try? await services.restartServer() }
                    }
                } label: {
                    Label(String(localized: "server.hero.restart",
                                 defaultValue: "Restart",
                                 comment: "Hero card button to restart the server"),
                          systemImage: "arrow.clockwise")
                        .labelStyle(.titleAndIcon)
                }
                .buttonStyle(.br(.normal))

                Button {
                    Task { await services.stopServer() }
                } label: {
                    Label(String(localized: "server.hero.stop",
                                 defaultValue: "Stop",
                                 comment: "Hero card button to stop the server"),
                          systemImage: "stop.fill")
                        .labelStyle(.titleAndIcon)
                }
                .buttonStyle(.br(.destructive))
            }

        case .starting, .stopping:
            Button(String(localized: "server.hero.working",
                          defaultValue: "Working…",
                          comment: "Hero card button label shown while the server is transitioning between states")) { }
                .buttonStyle(.br(.normal))
                .disabled(true)

        case .stopped, .failed:
            Button {
                _ = try? services.startServer()
            } label: {
                Label(String(localized: "server.hero.start",
                             defaultValue: "Start Server",
                             comment: "Hero card button to start the server"),
                      systemImage: "play.fill")
                    .labelStyle(.titleAndIcon)
            }
            .buttonStyle(.br(.primary))
            .disabled(!services.hasServer)
        }
    }

    private var pillStatus: StatusPill.Status {
        switch services.serverState {
        case .running:      return .running
        case .starting:     return .starting
        case .stopping:     return .stopping
        case .stopped:      return .stopped
        case .unresponsive: return .custom(color: theme.amberDot,
                                            label: String(localized: "server.hero.pill.unresponsive",
                                                          defaultValue: "Unresponsive",
                                                          comment: "Status pill label when the server process is alive but not answering health checks"),
                                            fillBg: true)
        case .failed:       return .error
        }
    }

    private var subtitle: String {
        let host = services.config.host
        let port = services.config.port
        switch services.serverState {
        case .running, .unresponsive:
            return String(localized: "server.hero.subtitle.listening",
                          defaultValue: "Listening on \(host):\(String(port))",
                          comment: "Hero subtitle while server is running; placeholders are host and port (port is plain integer, no grouping)")
        case .starting:
            return String(localized: "server.hero.subtitle.starting",
                          defaultValue: "Starting on \(host):\(String(port))…",
                          comment: "Hero subtitle while server is starting up; placeholders are host and port (port is plain integer, no grouping)")
        case .stopping:
            return String(localized: "server.hero.subtitle.stopping",
                          defaultValue: "Stopping…",
                          comment: "Hero subtitle while server is shutting down")
        case .stopped:
            return String(localized: "server.hero.subtitle.not_running",
                          defaultValue: "Not running",
                          comment: "Hero subtitle when server is stopped")
        case .failed(let m):
            return m
        }
    }

    @ViewBuilder
    private var heroBackground: some View {
        theme.groupBg
    }

    private var title: String {
        let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String
        let trimmed = version?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return trimmed.isEmpty ? "BigRabbit" : "BigRabbit \(trimmed)"
    }
}

// MARK: - Endpoints

private struct APIEndpointsList: View {
    let host: String
    let port: Int

    var body: some View {
        ListGroup {
            Row(label: String(localized: "server.endpoint.openai",
                              defaultValue: "OpenAI-compatible",
                              comment: "API endpoint row label for the OpenAI-compatible base URL")) {
                CodeChip(value: "http://\(host):\(port)/v1")
            }
            Row(label: String(localized: "server.endpoint.anthropic",
                              defaultValue: "Anthropic / Claude Code",
                              comment: "API endpoint row label for the Anthropic/Claude Code base URL")) {
                CodeChip(value: "http://\(host):\(port)")
            }
            Row(label: String(localized: "server.endpoint.health",
                              defaultValue: "Health probe",
                              comment: "API endpoint row label for the health probe URL"),
                isLast: true) {
                CodeChip(value: "http://\(host):\(port)/health")
            }
        }
    }
}
