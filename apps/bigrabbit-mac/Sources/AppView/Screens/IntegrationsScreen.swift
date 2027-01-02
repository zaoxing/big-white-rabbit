// Integrations: the coding agents `br launch` can start against the local
// server (Claude Code, Codex CLI, OpenCode), each as a command to copy.
//
// The server stores no integration settings, so nothing on this screen is
// saved: the model picker only decides whether the commands carry `--model`,
// and `--server` is added when the app's server is not at the CLI's default
// address.

import SwiftUI

struct IntegrationsScreen: View {
    @Environment(AppServices.self) private var services
    @State private var vm = IntegrationsScreenVM()

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            AgentsSection(vm: vm)
            ClaudeDirectSection(vm: vm)

            FooterBar(error: vm.lastError)
        }
        .task(id: "\(services.config.host):\(services.config.port)") {
            vm.setEndpoint(host: services.config.host, port: services.config.port,
                           apiKey: services.config.apiKey)
            await vm.load(client: services.client)
        }
    }
}

// MARK: - Agents

private struct AgentsSection: View {
    @Bindable var vm: IntegrationsScreenVM
    @Environment(\.brTheme) private var theme

    var body: some View {
        SectionHeader(
            String(localized: "integrations.section.agents",
                   defaultValue: "Coding Agents",
                   comment: "Section header for the coding agents that can be launched against the local server"),
            subtitle: String(localized: "integrations.section.agents.sub",
                             defaultValue: "Run a command in Terminal to start the agent against this server. The agent must already be installed.",
                             comment: "Subtitle for the Coding Agents section")
        )

        ListGroup {
            Row(
                label: String(localized: "integrations.agents.model",
                              defaultValue: "Model",
                              comment: "Row label for the model the launch commands name"),
                sublabel: String(localized: "integrations.agents.model.sub",
                                 defaultValue: "Server default uses the first model the server lists.",
                                 comment: "Sublabel for the Integrations model picker")
            ) {
                Popup(
                    selection: $vm.selectedModel,
                    width: .controlMedium,
                    options: vm.modelOptions
                )
            }
            agentRow(
                String(localized: "integrations.tool.claude_code",
                       defaultValue: "Claude Code",
                       comment: "Display name for the Claude Code integration"),
                .claude
            )
            agentRow(
                String(localized: "integrations.tool.codex_cli",
                       defaultValue: "Codex CLI",
                       comment: "Display name for the Codex CLI integration"),
                .codex
            )
            agentRow(
                String(localized: "integrations.tool.opencode",
                       defaultValue: "OpenCode",
                       comment: "Display name for the OpenCode integration"),
                .opencode,
                isLast: true
            )
        }
    }

    private func agentRow(
        _ name: String, _ agent: IntegrationsScreenVM.Agent, isLast: Bool = false
    ) -> some View {
        FreeRow(isLast: isLast) {
            VStack(alignment: .leading, spacing: 8) {
                Text(name)
                    .font(.brText(13, weight: .medium))
                    .foregroundStyle(theme.text)
                CommandBlock(command: vm.command(for: agent))
            }
        }
    }
}

// MARK: - Claude Code without `br launch`

private struct ClaudeDirectSection: View {
    var vm: IntegrationsScreenVM
    @State private var showAdvanced = false
    @Environment(\.brTheme) private var theme

    var body: some View {
        DisclosureGroup(isExpanded: $showAdvanced) {
            VStack(alignment: .leading, spacing: 6) {
                Text(String(localized: "integrations.setup.advanced.direct",
                            defaultValue: "Points the real `claude` binary at this server without `br launch`. It does not set the context size, which `br launch claude` reads from the server.",
                            comment: "Explanation of the advanced environment recipe for running claude directly"))
                    .font(.brText(11.5))
                    .foregroundStyle(theme.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                CommandBlock(command: vm.claudeEnvRecipe)
            }
            .padding(.top, 6)
        } label: {
            Text(String(localized: "integrations.setup.advanced.label",
                        defaultValue: "Advanced — run `claude` directly",
                        comment: "Disclosure label revealing the advanced env-var recipe for running claude directly"))
                .font(.brText(12, weight: .medium))
                .foregroundStyle(theme.textSecondary)
        }
        .padding(.horizontal, 18)
        .padding(.top, 12)
    }
}

/// Monospaced command block with a copy button.
private struct CommandBlock: View {
    let command: String
    var caption: String? = nil
    @Environment(\.brTheme) private var theme

    var body: some View {
        ZStack(alignment: .topTrailing) {
            VStack(alignment: .leading, spacing: 4) {
                Text(caption ?? String(localized: "integrations.command.terminal_caption",
                                       defaultValue: "$ Terminal",
                                       comment: "Caption above each shell command block"))
                    .font(.brText(10, weight: .semibold))
                    .foregroundStyle(theme.textTertiary)
                    .textCase(.uppercase)
                    .kerning(0.6)
                Text(command)
                    .font(.brMono(12))
                    .foregroundStyle(theme.text)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(12)
            .background(theme.codeBg)
            .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous)
                    .strokeBorder(theme.groupBorder, lineWidth: 0.5)
            )

            // Same quiet copy affordance as `CodeChip`/`CopyIconButton`
            // everywhere else — the previous locally-drawn boxed button was a
            // second copy-button style.
            CopyIconButton(
                value: command,
                helpText: String(localized: "integrations.command.copy",
                                 defaultValue: "Copy command",
                                 comment: "Tooltip for the copy button on a shell command block")
            )
            .padding(.top, 4)
            .padding(.trailing, 4)
        }
    }
}
