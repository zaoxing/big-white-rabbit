// Safety — request monitoring and tool-call review.
//
// One switch, then what the server reports: which models have probes, how
// requests were judged, and the latest decisions. The notes say plainly what
// Safety does not do, because a monitor that is assumed to block is worse
// than none.

import SwiftUI

struct SafetyScreen: View {
    @Environment(AppServices.self) private var services
    @Environment(\.brTheme) private var theme
    @State private var vm = SafetyScreenVM()

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            SectionHeader(
                String(localized: "safety.section.review.title",
                       defaultValue: "Request Review",
                       comment: "Section header on the Safety screen above the on/off switch"),
                subtitle: String(localized: "safety.section.review.subtitle",
                                 defaultValue: "Reads the model's activations for signs of injected instructions, hijacked tool calls and harmful replies. Off by default.",
                                 comment: "Subtitle explaining what Safety does")
            )
            ListGroup {
                Row(
                    label: String(localized: "safety.row.enabled.label",
                                  defaultValue: "Review requests",
                                  comment: "Row label for the switch that turns Safety on"),
                    sublabel: String(localized: "safety.row.enabled.sub",
                                     defaultValue: "Changing this restarts the server.",
                                     comment: "Sublabel under the Safety switch")
                ) {
                    RowSwitch(isOn: Binding(
                        get: { vm.enabled },
                        set: { on in
                            vm.enabled = on
                            vm.setEnabled(on, services: services)
                        }
                    ))
                    .disabled(vm.isApplying)
                }
                Row(
                    label: String(localized: "safety.row.state.label",
                                  defaultValue: "State",
                                  comment: "Row label for the current Safety state"),
                    sublabel: stateDetail,
                    isLast: true
                ) {
                    StatusPill(status: statePill)
                }
            }

            if vm.enabled {
                SectionHeader(String(localized: "safety.section.limits.title",
                                      defaultValue: "What to Expect",
                                      comment: "Section header above the notes on what Safety does and does not do"))
                ListGroup {
                    Row(label: String(localized: "safety.note.held.label",
                                      defaultValue: "Replies arrive all at once",
                                      comment: "Note title: replies are not streamed while Safety is on"),
                        sublabel: String(localized: "safety.note.held.sub",
                                         defaultValue: "A covered model's reply is held until its review ends, so text does not stream word by word.",
                                         comment: "Note detail about held replies"))
                    Row(label: String(localized: "safety.note.tools.label",
                                      defaultValue: "Flagged tool calls are not blocked",
                                      comment: "Note title: Safety flags tool calls but still returns them"),
                        sublabel: String(localized: "safety.note.tools.sub",
                                         defaultValue: "The call is still returned to your client, which must ask GET /v1/safety/tool-calls/{id} before running it.",
                                         comment: "Note detail about flagged tool calls"))
                    Row(label: String(localized: "safety.note.calibration.label",
                                      defaultValue: "Treat flags as hints",
                                      comment: "Note title: the probes are not fully calibrated"),
                        sublabel: String(localized: "safety.note.calibration.sub",
                                         defaultValue: "The bundled probes were fitted to another build of the weights; only the injected-text cutoff was set on these.",
                                         comment: "Note detail about probe calibration"),
                        isLast: true)
                }
            }

            modelsSection
            if let status = vm.status, status.enabled {
                requestsSection(status)
                decisionsSection(status)
            }

            FooterBar(
                hint: vm.needsRestart
                    ? String(localized: "safety.footer.restart",
                             defaultValue: "The running server was started with a different setting. Restart it to apply.",
                             comment: "Footer hint when the saved Safety choice differs from the running server")
                    : nil,
                error: vm.lastError
            )
        }
        .task { vm.start(services: services) }
        .onDisappear { vm.stop() }
    }

    // MARK: - State

    private var statePill: StatusPill.Status {
        if vm.isApplying { return .starting }
        guard let status = vm.status else { return .stopped }
        if !status.enabled {
            return .custom(color: theme.textTertiary,
                           label: String(localized: "safety.state.off", defaultValue: "Off",
                                         comment: "Safety state pill: off"),
                           fillBg: false)
        }
        switch status.mode {
        case "active":
            return .custom(color: theme.greenDot,
                           label: String(localized: "safety.state.active", defaultValue: "Reviewing",
                                         comment: "Safety state pill: replies are held and reviewed"),
                           fillBg: true)
        case "monitor":
            return .custom(color: theme.blueDot,
                           label: String(localized: "safety.state.monitor", defaultValue: "Recording",
                                         comment: "Safety state pill: replies stream and decisions are recorded"),
                           fillBg: true)
        default:
            return .custom(color: theme.textTertiary,
                           label: String(localized: "safety.state.waiting", defaultValue: "Waiting for a model",
                                         comment: "Safety state pill: on, but no covered model is loaded"),
                           fillBg: false)
        }
    }

    private var stateDetail: String? {
        guard let status = vm.status else {
            return String(localized: "safety.state.detail.stopped",
                          defaultValue: "The server is not running.",
                          comment: "Safety state detail when the server cannot be reached")
        }
        guard status.enabled else { return nil }
        if status.mode == nil {
            return String(localized: "safety.state.detail.waiting",
                          defaultValue: "Reviews start when a covered model is loaded.",
                          comment: "Safety state detail when on but no covered model is loaded")
        }
        return status.probes.isEmpty ? nil : status.probes.joined(separator: ", ")
    }

    // MARK: - Models

    @ViewBuilder
    private var modelsSection: some View {
        if let models = vm.status?.models, !models.isEmpty {
            SectionHeader(
                String(localized: "safety.section.models.title",
                       defaultValue: "Models",
                       comment: "Section header above the list of models and whether Safety covers them"),
                subtitle: String(localized: "safety.section.models.subtitle",
                                 defaultValue: "Only models with bundled probes are reviewed. The others answer unreviewed.",
                                 comment: "Subtitle explaining model coverage")
            )
            ListGroup {
                ForEach(Array(models.enumerated()), id: \.element.id) { index, model in
                    Row(label: model.id,
                        sublabel: model.covered ? nil : model.reason,
                        isLast: index == models.count - 1) {
                        StatusPill(status: model.covered
                            ? .custom(color: theme.greenDot,
                                      label: String(localized: "safety.model.covered", defaultValue: "Covered",
                                                    comment: "Pill on a model Safety can review"),
                                      fillBg: true)
                            : .custom(color: theme.textTertiary,
                                      label: String(localized: "safety.model.uncovered", defaultValue: "Not covered",
                                                    comment: "Pill on a model Safety cannot review"),
                                      fillBg: false))
                    }
                }
            }
        }
    }

    // MARK: - Requests

    @ViewBuilder
    private func requestsSection(_ status: SafetyStatusDTO) -> some View {
        SectionHeader(String(localized: "safety.section.requests.title",
                              defaultValue: "Requests Since Start",
                              comment: "Section header above the request outcome counts"))
        ListGroup {
            let outcomes = status.requests.sorted { $0.key < $1.key }
            if outcomes.isEmpty {
                Row(label: String(localized: "safety.requests.none",
                                  defaultValue: "No reviewed requests yet",
                                  comment: "Empty state for the request outcome counts"),
                    isLast: true)
            } else {
                ForEach(Array(outcomes.enumerated()), id: \.element.key) { index, item in
                    Row(label: item.key.replacingOccurrences(of: "_", with: " ").capitalized,
                        isLast: index == outcomes.count - 1) {
                        Text("\(item.value)")
                            .font(.brMono(12))
                            .foregroundStyle(theme.textSecondary)
                    }
                }
            }
        }
    }

    // MARK: - Decisions

    @ViewBuilder
    private func decisionsSection(_ status: SafetyStatusDTO) -> some View {
        SectionHeader(
            String(localized: "safety.section.decisions.title",
                   defaultValue: "Recent Tool-Call Decisions",
                   comment: "Section header above the latest tool-call decisions"),
            subtitle: String(localized: "safety.section.decisions.subtitle",
                             defaultValue: "Newest first. Names, scores and reasons only: no prompt or reply text is kept.",
                             comment: "Subtitle under the recent decisions header")
        )
        ListGroup {
            if status.toolCalls.isEmpty {
                Row(label: String(localized: "safety.decisions.none",
                                  defaultValue: "No tool calls reviewed yet",
                                  comment: "Empty state for the recent decisions list"),
                    isLast: true)
            } else {
                ForEach(Array(status.toolCalls.enumerated()), id: \.offset) { index, decision in
                    Row(label: decision.toolName ?? "—",
                        sublabel: decision.reason,
                        isLast: index == status.toolCalls.count - 1) {
                        HStack(spacing: 8) {
                            if let score = decision.riskScore {
                                Text(String(format: "%.2f", score))
                                    .font(.brMono(11))
                                    .foregroundStyle(theme.textTertiary)
                            }
                            StatusPill(status: pill(for: decision.recommendation))
                        }
                    }
                }
            }
        }
    }

    private func pill(for recommendation: String?) -> StatusPill.Status {
        switch recommendation {
        case "continue":
            return .custom(color: theme.greenDot,
                           label: String(localized: "safety.decision.continue", defaultValue: "Continue",
                                         comment: "Decision pill: the tool call looks fine"),
                           fillBg: false)
        case "ask_user":
            return .custom(color: theme.amberDot,
                           label: String(localized: "safety.decision.ask_user", defaultValue: "Ask first",
                                         comment: "Decision pill: the client should ask the user before running the call"),
                           fillBg: true)
        case let other?:
            return .custom(color: theme.blueDot,
                           label: other.replacingOccurrences(of: "_", with: " ").capitalized,
                           fillBg: true)
        case nil:
            return .stopped
        }
    }
}
