// PR 7 — Status screen. Lays out:
//   • ServerHeroCard (the same card the Server screen mounts; defined in
//     ServerScreen.swift)
//   • Serving Stats — prefill/cache tiles + average speed from /admin/api/stats
//   • Usage — per-model totals from /admin/api/usage
//   • Active Now — active_models slice from /api/stats
//   • System — model memory + uptime from /api/stats, RAM and thermal state
//     read locally
//   • Updates — release check status + auto-check/auto-notify prefs
//
// Every figure from the server counts from when it started: it keeps no
// stats database, so there is one set of counters and one way to clear it.
//
// Polling is on-screen-only: a 5s timer ticks while the view is visible.

import SwiftUI

struct StatusScreen: View {
    @Environment(AppServices.self) private var services
    @State private var vm = StatusScreenVM()

    @State private var showingClearStatsConfirm = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Same hero card the Server screen uses (br-screens.jsx:75
            // and :833 reuse `ServerHero`). Pass no VM — Status doesn't
            // expose port/host editors, so Restart just bounces the cached
            // endpoint.
            ServerHeroCard()

            SectionHeader(String(localized: "status.session_stats",
                                  defaultValue: "Serving Stats",
                                  comment: "Section header for the serving stats tiles")) {
                Button {
                    showingClearStatsConfirm = true
                } label: {
                    Image(systemName: "trash")
                        .font(.system(size: 11, weight: .semibold))
                }
                .buttonStyle(.br(.plain, size: .small))
                .help(String(localized: "status.clear.help",
                             defaultValue: "Clear stats",
                             comment: "Tooltip on the button that resets the serving stats"))
                .disabled(vm.stats == nil)
            }
            StatTilesRow(stats: vm.stats)

            SectionHeader(String(localized: "status.speed.section_label",
                                  defaultValue: "Average Speed",
                                  comment: "Header label above average serving speed metrics"))
            AverageSpeedTilesRow(stats: vm.stats)

            UsageHistoryView()

            SectionHeader(String(localized: "status.section.active_now",
                                  defaultValue: "Active Now",
                                  comment: "Section header for the currently active models list"))
            ActiveNowList(models: vm.stats?.activeModels.models ?? [])

            SectionHeader(String(localized: "status.section.system",
                                  defaultValue: "System",
                                  comment: "Section header for system status rows"),
                          subtitle: vm.systemSubtitle)
            ListGroup {
                Row(
                    label: String(localized: "status.row.model_memory",
                                  defaultValue: "Model Memory",
                                  comment: "Row label for the memory held by loaded model weights"),
                    sublabel: String(localized: "status.row.model_memory.sub",
                                     defaultValue: "Loaded model weights · of the memory budget",
                                     comment: "Sublabel for the model memory row: loaded weights against the budget for them")
                ) {
                    ModelMemoryTrailing(memory: vm.stats?.memory)
                }
                Row(label: String(localized: "status.row.system_ram",
                                  defaultValue: "System RAM",
                                  comment: "Row label for system RAM")) {
                    SystemRamTrailing(metrics: vm.metrics)
                }
                Row(label: String(localized: "status.row.thermal_state",
                                  defaultValue: "Thermal State",
                                  comment: "Row label for thermal state")) {
                    ThermalTrailing(state: vm.metrics.thermalState)
                }
                Row(label: String(localized: "status.row.server_uptime",
                                  defaultValue: "Server Uptime",
                                  comment: "Row label for server uptime")) {
                    Text(vm.uptimeText)
                        .font(.brMono(12))
                }
                Row(label: String(localized: "status.row.version",
                                  defaultValue: "BigRabbit Version",
                                  comment: "Row label for the running BigRabbit version"),
                    isLast: true) {
                    Text(vm.versionText)
                        .font(.brMono(12))
                        .foregroundStyle(.secondary)
                }
            }

            SectionHeader(String(localized: "status.updates.title",
                                  defaultValue: "Updates",
                                  comment: "Section header for the updates section"))
            UpdatesSection(updates: services.updates)

            FooterBar(error: vm.lastError)
        }
        .task {
            await vm.start(client: services.client)
        }
        .onDisappear { vm.stop() }
        .confirmationDialog(
            String(localized: "status.confirm.clear",
                   defaultValue: "Clear the serving stats? Usage figures reset too.",
                   comment: "Confirmation dialog title for resetting the serving stats and usage figures"),
            isPresented: $showingClearStatsConfirm,
            titleVisibility: .visible
        ) {
            Button(String(localized: "status.confirm.clear_button",
                          defaultValue: "Clear",
                          comment: "Destructive clear button inside stats clear confirmation dialogs"),
                   role: .destructive) {
                Task { await vm.clearStats() }
            }
            Button(String(localized: "common.cancel",
                          defaultValue: "Cancel",
                          comment: "Common cancel button label"),
                   role: .cancel) {}
        }
    }
}

// MARK: - Stat tiles

private struct StatTilesRow: View {
    let stats: StatsDTO?

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            StatTile(
                label: String(localized: "status.tile.total",
                              defaultValue: "Total Prefill Tokens",
                              comment: "Stat tile label for total prefill tokens processed"),
                value: stats.map { fmtNum($0.totalPromptTokens) } ?? "—"
            )
            StatTile(
                label: String(localized: "status.tile.cached",
                              defaultValue: "Cached Tokens",
                              comment: "Stat tile label for cached tokens"),
                value: stats.map { fmtNum($0.totalCachedTokens) } ?? "—"
            )
            StatTile(
                label: String(localized: "status.tile.cache_efficiency",
                              defaultValue: "Cache Efficiency",
                              comment: "Stat tile label for cache efficiency percentage"),
                value: stats.map { StatusScreenVM.cacheEfficiencyText($0.cacheEfficiency) } ?? "—"
            )
        }
        .padding(.horizontal, 14)
        .padding(.bottom, 4)
    }
}

private struct StatTile: View {
    enum AccentRole { case neutral, success, warning, danger }

    let label: String
    let value: String
    var sub: String?
    var accentRole: AccentRole = .neutral

    @Environment(\.brTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(label)
                .font(.brText(11.5, weight: .medium))
                .foregroundStyle(theme.textSecondary)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
            Text(value)
                .font(.brDisplay(25, weight: .bold))
                .kerning(-0.4)
                .foregroundStyle(accentColor)
                .lineLimit(1)
                .minimumScaleFactor(0.6)
            if let sub {
                Text(sub)
                    .font(.brText(11))
                    .foregroundStyle(theme.textTertiary)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 14)
        .frame(maxWidth: .infinity, minHeight: 88, alignment: .topLeading)
        .background(theme.groupBg)
        .overlay(alignment: .topLeading) {
            // A short bar of the accent: the tile's only ornament.
            Capsule().fill(theme.accent.opacity(0.85)).frame(width: 26, height: 3).padding(.leading, 16)
        }
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(theme.groupBorder, lineWidth: 1)
        )
        .shadow(color: Color.black(theme.groupShadowOpacity), radius: 10, x: 0, y: 3)
    }

    private var accentColor: Color {
        switch accentRole {
        case .neutral: return theme.text
        case .success: return theme.greenDot
        case .warning: return theme.amberDot
        case .danger:  return theme.redDot
        }
    }
}

private struct AverageSpeedTilesRow: View {
    let stats: StatsDTO?

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            StatTile(
                label: String(localized: "status.speed.prompt_processing.tile",
                              defaultValue: "Prompt Processing (excl. cached)",
                              comment: "Tile label for average prompt-processing speed excluding cached tokens"),
                value: stats.map { String(format: "%.1f tok/s", $0.avgPrefillTps) } ?? "—"
            )
            StatTile(
                label: String(localized: "status.speed.token_generation",
                              defaultValue: "Token Generation",
                              comment: "Label for average token-generation speed"),
                value: stats.map { String(format: "%.1f tok/s", $0.avgGenerationTps) } ?? "—"
            )
        }
        .padding(.horizontal, 14)
        .padding(.bottom, 4)
    }
}

// MARK: - System rows

private struct ModelMemoryTrailing: View {
    let memory: StatsDTO.MemoryDTO?
    @Environment(\.brTheme) private var theme

    var body: some View {
        HStack(spacing: 10) {
            ProgressBar(progress: StatusScreenVM.modelMemoryProgress(memory), tint: theme.blueDot)
                .frame(width: 140)
            Text(StatusScreenVM.modelMemoryText(memory))
                .font(.brMono(11))
                .foregroundStyle(theme.textSecondary)
                .frame(minWidth: 110, alignment: .trailing)
        }
    }
}

private struct SystemRamTrailing: View {
    let metrics: SystemMetricsPoller
    @Environment(\.brTheme) private var theme

    var body: some View {
        HStack(spacing: 10) {
            ProgressBar(progress: progress, tint: theme.text.opacity(0.7))
                .frame(width: 140)
            Text(labelText)
                .font(.brMono(11))
                .foregroundStyle(theme.textSecondary)
                .frame(minWidth: 110, alignment: .trailing)
        }
    }

    private var progress: Double {
        guard let used = metrics.ramUsedBytes,
              let total = metrics.ramTotalBytes,
              total > 0
        else { return 0 }
        return Double(used) / Double(total)
    }

    private var labelText: String {
        guard let used = metrics.ramUsedBytes,
              let total = metrics.ramTotalBytes
        else { return "—" }
        let u = SystemMetricsPoller.formatBytesAsGiB(used)
        let t = SystemMetricsPoller.formatBytesAsGiB(total)
        return "\(u) / \(t) GB"
    }
}

private struct ThermalTrailing: View {
    let state: ProcessInfo.ThermalState
    @Environment(\.brTheme) private var theme

    var body: some View {
        let severity = SystemMetricsPoller.severity(for: state)
        HStack(spacing: 8) {
            Circle()
                .fill(color(for: severity))
                .frame(width: 8, height: 8)
            Text(SystemMetricsPoller.label(for: severity))
                .font(.brText(12))
                .foregroundStyle(theme.text)
        }
    }

    private func color(for severity: ThermalSeverity) -> Color {
        switch severity {
        case .nominal:               return theme.greenDot
        case .fair, .serious:        return theme.amberDot
        case .critical:              return theme.redDot
        }
    }
}

// MARK: - Active Now

private struct ActiveNowList: View {
    let models: [StatsDTO.ActiveModelDTO]
    @Environment(\.brTheme) private var theme

    var body: some View {
        ListGroup {
            if models.isEmpty {
                FreeRow(isLast: true) {
                    Text(String(localized: "status.active_now.empty",
                                defaultValue: "Server idle — no models loaded",
                                comment: "Empty-state text shown when the Active Now list has no entries"))
                        .font(.brText(12))
                        .foregroundStyle(theme.textTertiary)
                        .frame(maxWidth: .infinity, alignment: .center)
                        .padding(.vertical, 12)
                }
            } else {
                ForEach(Array(models.enumerated()), id: \.element.id) { index, model in
                    Row(label: model.id, isLast: index == models.count - 1) {
                        HStack(spacing: 12) {
                            modelStateBadge(for: model)
                            Text(model.estimatedSizeFormatted ?? "—")
                                .font(.brMono(11))
                                .foregroundStyle(theme.textSecondary)
                                .frame(minWidth: 60, alignment: .trailing)
                        }
                    }
                }
            }
        }
    }

    /// Requests the model is serving right now. The server reports one
    /// count per loaded model and has no separate waiting state.
    @ViewBuilder
    private func modelStateBadge(for model: StatsDTO.ActiveModelDTO) -> some View {
        let inFlight = model.inFlight ?? 0
        if inFlight > 0 {
            StatusPill(status: .custom(color: theme.greenDot,
                                        label: String(localized: "status.active_now.badge.in_flight",
                                                      defaultValue: "In flight: \(inFlight)",
                                                      comment: "Active Now badge: number of requests the model is serving right now; placeholder is the count"),
                                        fillBg: true))
        } else {
            StatusPill(status: .custom(color: theme.textTertiary,
                                        label: String(localized: "status.active_now.badge.loaded",
                                                      defaultValue: "Loaded",
                                                      comment: "Active Now badge: model is loaded but idle"),
                                        fillBg: true))
        }
    }
}

// MARK: - Updates section

private struct UpdatesSection: View {
    // Reads UpdateController directly so SwiftUI redraws only for the
    // observable update properties used by this section.
    let updates: UpdateController
    @Environment(\.brTheme) private var theme

    var body: some View {
        ListGroup {
            FreeRow {
                HStack(spacing: 12) {
                    Squircle(systemSymbol: "arrow.down.circle.fill",
                             size: 32,
                             gradient: SquircleGradient.update)
                    VStack(alignment: .leading, spacing: 2) {
                        primaryLine
                        secondaryLine
                    }
                    Spacer(minLength: 8)
                    actionButton
                }
            }
            Row(
                label: String(localized: "status.updates.channel",
                              defaultValue: "Update Channel",
                              comment: "Row label for selecting the app update channel"),
                sublabel: String(localized: "status.updates.channel.sub",
                                 defaultValue: "Stable, release candidate, or dev builds",
                                 comment: "Sublabel for the update channel picker")
            ) {
                Popup(
                    selection: Binding(
                        get: { updates.channel },
                        set: { updates.channel = $0 }
                    ),
                    width: .controlMedium,
                    options: UpdateChannel.allCases.map { ($0, $0.displayName) }
                )
            }
            Row(
                label: String(localized: "status.updates.auto_check",
                              defaultValue: "Automatically Check",
                              comment: "Row label for the auto-check updates toggle"),
                sublabel: String(localized: "status.updates.auto_check.sub",
                                 defaultValue: "Look for updates daily in the background",
                                 comment: "Sublabel for the auto-check toggle")
            ) {
                RowSwitch(isOn: Binding(
                    get: { updates.autoCheck },
                    set: { updates.autoCheck = $0 }
                ))
            }
            Row(
                label: String(localized: "status.updates.auto_download",
                              defaultValue: "Notify About Updates",
                              comment: "Row label for the automatic update notification toggle"),
                sublabel: String(localized: "status.updates.auto_download.sub",
                                 defaultValue: "Show release notes before downloading in the background",
                                 comment: "Sublabel for the automatic update notification toggle"),
                isLast: true
            ) {
                RowSwitch(isOn: Binding(
                    get: { updates.autoNotify },
                    set: { updates.autoNotify = $0 }
                ))
            }
        }
    }

    @ViewBuilder
    private var primaryLine: some View {
        switch updates.state {
        case .checking:
            Text(String(localized: "status.updates.checking_primary",
                        defaultValue: "Checking for updates…",
                        comment: "Primary update status line while a check is in progress"))
                .font(.brText(13, weight: .medium))
                .foregroundStyle(theme.text)
        case .available(let upd), .ready(let upd):
            Text(String(localized: "status.updates.available_primary",
                        defaultValue: "BigRabbit \(upd.version) is available",
                        comment: "Primary update status line when a new version is available; placeholder is the version string"))
                .font(.brText(13, weight: .medium))
                .foregroundStyle(theme.text)
        case .downloading:
            Text(String(localized: "status.updates.downloading_primary",
                        defaultValue: "Downloading update…",
                        comment: "Primary update status line while the new build is downloading"))
                .font(.brText(13, weight: .medium))
                .foregroundStyle(theme.text)
        case .idle:
            Text(updates.lastError == nil
                 ? String(localized: "status.updates.up_to_date_primary",
                          defaultValue: "BigRabbit is up to date",
                          comment: "Primary update status line when no update is available")
                 : String(localized: "status.updates.error_primary",
                          defaultValue: "Update check failed",
                          comment: "Primary update status line when checking for updates failed"))
                .font(.brText(13, weight: .medium))
                .foregroundStyle(theme.text)
        }
    }

    @ViewBuilder
    private var secondaryLine: some View {
        switch updates.state {
        case .checking:
            Text(String(localized: "status.updates.checking_secondary",
                        defaultValue: "Checking GitHub releases…",
                        comment: "Secondary update status line while a check is in progress"))
                .font(.brText(11))
                .foregroundStyle(theme.textSecondary)
        case .available(let upd):
            Text(String(localized: "status.updates.available_secondary",
                        defaultValue: "Ready to download · \(upd.sizeText ?? "—")",
                        comment: "Secondary update status line when a new version is available; placeholder is the download size or em dash"))
                .font(.brText(11))
                .foregroundStyle(theme.textSecondary)
        case .downloading(let pct):
            Text(String(localized: "status.updates.downloading_secondary",
                        defaultValue: "Downloading · \(pct)%",
                        comment: "Secondary update status line during download; placeholder is the percent complete"))
                .font(.brText(11))
                .foregroundStyle(theme.textSecondary)
        case .ready(let upd):
            Text(String(localized: "status.updates.ready_secondary",
                        defaultValue: "\(upd.version) is ready to install",
                        comment: "Secondary update status line once the staged bundle is ready; placeholder is the version"))
                .font(.brText(11))
                .foregroundStyle(theme.textSecondary)
        case .idle(let lastChecked):
            Text(updates.lastError ?? lastCheckedText(lastChecked))
                .font(.brText(11))
                .foregroundStyle(theme.textSecondary)
        }
    }

    @ViewBuilder
    private var actionButton: some View {
        switch updates.state {
        case .available, .ready:
            Button(String(localized: "status.updates.install",
                          defaultValue: "Review Update",
                          comment: "Updates action button to review release notes before installing")) {
                updates.requestUpdateConfirmation()
            }
                .buttonStyle(.br(.primary, size: .small))
        case .downloading(let pct):
            Button(String(localized: "status.updates.downloading_button",
                          defaultValue: "Downloading… \(pct)%",
                          comment: "Updates action button label while the download is in progress; placeholder is the percent complete")) { }
                .buttonStyle(.br(.normal, size: .small))
                .disabled(true)
        case .checking:
            Button(String(localized: "status.updates.checking_button",
                          defaultValue: "Checking…",
                          comment: "Updates action button label while a check is in progress")) { }
                .buttonStyle(.br(.normal, size: .small))
                .disabled(true)
        case .idle:
            Button(String(localized: "status.updates.check",
                          defaultValue: "Check Now",
                          comment: "Updates action button label to trigger a manual update check")) {
                updates.checkForUpdates()
            }
                .buttonStyle(.br(.normal, size: .small))
        }
    }

    private func lastCheckedText(_ date: Date?) -> String {
        guard let date else {
            return String(localized: "status.updates.never_checked",
                          defaultValue: "Never checked",
                          comment: "Secondary update line when there is no prior check timestamp")
        }
        let formatter = DateFormatter()
        formatter.dateStyle = .none
        formatter.timeStyle = .short
        let calendar = Calendar.current
        if calendar.isDateInToday(date) {
            return String(localized: "status.updates.last_checked_today",
                          defaultValue: "Last checked today at \(formatter.string(from: date))",
                          comment: "Last-checked text when the last check was today; placeholder is the local time")
        }
        formatter.dateStyle = .medium
        return String(localized: "status.updates.last_checked_date",
                      defaultValue: "Last checked \(formatter.string(from: date))",
                      comment: "Last-checked text when the last check was before today; placeholder is the formatted date and time")
    }
}

// MARK: - Helpers

private func fmtNum(_ n: Int) -> String {
    let v = Double(n)
    if v >= 1e9 { return String(format: "%.2fB", v / 1e9) }
    if v >= 1e6 { return String(format: "%.2fM", v / 1e6) }
    if v >= 1e3 { return String(format: "%.1fK", v / 1e3) }
    return String(n)
}
