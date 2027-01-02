// AppView shell. NavigationSplitView backed by the `AppSection` enum, one
// sidebar row per screen, grouped into Server / Models / Benchmark / General
// sections. Sized close to the minimum comfortable settings window so the
// first open does not feel oversized, while still surviving a resize.
//
// The shell is the entry point for the menubar's `Admin Panel` item and is
// hosted in the SwiftUI `Window` scene declared in `BigRabbitApp.swift`.

import AppKit
import MarkdownUI
import SwiftUI

struct AppView: View {
    @State private var selection: AppSection? = .status
    @State private var presentedUpdate: AvailableUpdate?

    @Environment(\.colorScheme) private var scheme
    @Environment(AppServices.self) private var services

    var body: some View {
        let theme = scheme == .dark ? BRTheme.dark : BRTheme.light
        let section = selectedSection

        // The app's own rail, not a system sidebar: it is the brand's surface, it
        // carries the server's state, and it never collapses.
        HStack(spacing: 0) {
            BrandSidebar(selection: bindingForSelection())
            ContentScaffold(section: section, detailTitle: detailTitle) {
                screen(for: section)
            }
        }
        .frame(minWidth: 920, idealWidth: 960, minHeight: 620, idealHeight: 660)
        // The page says its own name, large, so the title bar does not repeat it; and it
        // takes the canvas's colour so the rail and the page run to the top of the window.
        .toolbar(removing: .title)
        .toolbarBackground(.hidden, for: .windowToolbar)
        .tint(theme.accent)
        // The theme resolves this through the dynamic macOS window color so
        // the shell tracks System Settings instead of a fixed canvas color.
        .background(theme.windowBg)
        .environment(\.brTheme, theme)
        .onChange(of: services.requestedSection, initial: true) { _, requested in
            // A screen asked us to navigate elsewhere (e.g. "Edit on
            // Server →" from the per-model Profiles tab). Clear the
            // request after applying so the same section can be requested
            // twice in a row. `initial: true` also applies a request set
            // before the window first mounted (e.g. "Model Settings…" from
            // the menubar while AppView had never been opened).
            if let requested {
                if requested != .models { services.modelDetailID = nil }
                selection = requested
                services.requestedSection = nil
            }
        }
        .onChange(of: services.updates.confirmationUpdate, initial: true) { _, update in
            presentedUpdate = update
        }
        .sheet(item: $presentedUpdate, onDismiss: {
            services.updates.dismissUpdateConfirmation()
        }) { update in
            UpdateConfirmationSheet(
                update: update,
                updates: services.updates,
                onLater: {
                    services.updates.deferUpdate(update)
                    presentedUpdate = nil
                },
                onConfirm: {
                    services.updates.confirmUpdate(update)
                    presentedUpdate = nil
                }
            )
                .environment(\.brTheme, theme)
        }
    }

    /// Drilling out of ModelSettingsScreen via the sidebar (changing section)
    /// must clear the per-model detail id so we don't accidentally re-enter
    /// the detail when the user returns to Models.
    private func bindingForSelection() -> Binding<AppSection?> {
        Binding(
            get: { selection },
            set: { newValue in
                guard let newValue else { return }
                if newValue != .models { services.modelDetailID = nil }
                selection = newValue
            }
        )
    }

    private var selectedSection: AppSection {
        selection ?? .status
    }

    private var detailTitle: String? {
        if selectedSection == .models, let id = services.modelDetailID, !id.isEmpty {
            return id
        }
        return nil
    }

    @ViewBuilder
    private func screen(for section: AppSection) -> some View {
        switch section {
        case .server:       ServerScreen()
        case .appearance:   AppearanceScreen()
        case .status:       StatusScreen()
        case .logs:         LogsScreen()
        case .models:
            if let id = services.modelDetailID {
                ModelSettingsScreen(modelID: id)
            } else {
                ModelsScreen()
            }
        case .downloads:    DownloadsScreen()
        case .integrations: IntegrationsScreen()
        case .throughputBench: ThroughputBenchScreen(vm: services.throughputBench)
        case .contextBench:    ContextBenchScreen(vm: services.contextBench)
        case .safety:       SafetyScreen()
        case .about:        AboutScreen()
        }
    }
}

// MARK: - Update confirmation

@MainActor
private struct UpdateConfirmationSheet: View {
    let update: AvailableUpdate
    let updates: UpdateController
    let onLater: () -> Void
    let onConfirm: () -> Void

    @Environment(\.brTheme) private var theme

    private var trimmedNotes: String {
        update.notes.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private var noteBlocks: [ReleaseNotesBlock] {
        ReleaseNotesHTML.blocks(from: trimmedNotes)
    }

    private var isStaged: Bool {
        if case .ready(let ready) = updates.state {
            return ready.version == update.version
        }
        return false
    }

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            notesBody
            Divider()
            footer
        }
        .frame(width: 680, height: 560)
        .background(theme.windowBg)
    }

    private var header: some View {
        HStack(spacing: 12) {
            Squircle(systemSymbol: "arrow.down.circle.fill",
                     size: 34,
                     gradient: SquircleGradient.update)
            VStack(alignment: .leading, spacing: 4) {
                Text(String(localized: "update.confirm.title",
                            defaultValue: "BigRabbit \(update.version) is available",
                            comment: "Update confirmation sheet title; placeholder is the version"))
                    .font(.brText(17, weight: .semibold))
                    .foregroundStyle(theme.text)
                Text(String(localized: "update.confirm.subtitle",
                            defaultValue: "Review the release notes before downloading and relaunching.",
                            comment: "Subtitle for the update confirmation sheet"))
                    .font(.brText(12))
                    .foregroundStyle(theme.textSecondary)
            }
            Spacer()
            Button {
                NSWorkspace.shared.open(update.htmlURL)
            } label: {
                Image(systemName: "arrow.up.right.square")
                    .font(.system(size: 13, weight: .semibold))
            }
            .buttonStyle(.br(.plain, size: .small))
            .help(String(localized: "update.confirm.view_release",
                         defaultValue: "View release on GitHub",
                         comment: "Tooltip for the release link button in the update confirmation sheet"))
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 16)
    }

    @ViewBuilder
    private var notesBody: some View {
        if trimmedNotes.isEmpty {
            VStack(spacing: 10) {
                Image(systemName: "doc.text.magnifyingglass")
                    .font(.system(size: 30, weight: .light))
                    .foregroundStyle(theme.textTertiary)
                Text(String(localized: "update.confirm.empty_notes",
                            defaultValue: "This release does not include detailed notes.",
                            comment: "Empty state when a GitHub release has no release notes"))
                    .font(.brText(13))
                    .foregroundStyle(theme.textSecondary)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .padding(24)
        } else {
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 16) {
                    ForEach(noteBlocks) { block in
                        switch block {
                        case .markdown(let text):
                            Markdown(text)
                                .markdownTheme(.docC)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .textSelection(.enabled)
                        case .imageGroup(let images):
                            ReleaseNotesImageGroup(images: images)
                        }
                    }
                }
                .padding(20)
            }
        }
    }

    private var footer: some View {
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 3) {
                Text(String(localized: "update.confirm.size",
                            defaultValue: "Download size: \(update.sizeText ?? "Unknown")",
                            comment: "Update confirmation download size line; placeholder is a formatted byte size or Unknown"))
                    .font(.brText(11))
                    .foregroundStyle(theme.textSecondary)
                Text(String(localized: "update.confirm.restart_notice",
                            defaultValue: "BigRabbit will quit, install the update, and relaunch.",
                            comment: "Notice explaining what happens after confirming an update"))
                    .font(.brText(11))
                    .foregroundStyle(theme.textTertiary)
            }
            Spacer()
            Button(String(localized: "update.confirm.later",
                          defaultValue: "Later",
                          comment: "Dismiss button in the update confirmation sheet")) {
                onLater()
            }
            .buttonStyle(.br(.normal))
            Button(primaryButtonTitle) {
                onConfirm()
            }
            .buttonStyle(.br(.primary))
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
    }

    private var primaryButtonTitle: String {
        if isStaged {
            return String(localized: "update.confirm.install_ready",
                          defaultValue: "Install & Relaunch",
                          comment: "Primary button when the update is already staged")
        }
        return String(localized: "update.confirm.install",
                      defaultValue: "Download, Install & Relaunch",
                      comment: "Primary button to download, install, and relaunch")
    }
}

private enum ReleaseNotesBlock: Identifiable {
    case markdown(String)
    case imageGroup([ReleaseNotesImage])

    var id: String {
        switch self {
        case .markdown(let text):
            return "markdown:\(text.hashValue)"
        case .imageGroup(let images):
            return "images:\(images.map(\.id).joined(separator: ","))"
        }
    }
}

private struct ReleaseNotesImage: Identifiable, Equatable {
    let url: URL
    let alt: String

    var id: String { "\(url.absoluteString):\(alt)" }
}

private enum ReleaseNotesHTML {
    private static let imageParagraphPattern = #"(?is)<p\b[^>]*>\s*((?:<img\b[^>]*>\s*)+)</p>"#
    private static let imagePattern = #"(?is)<img\b([^>]*)>"#
    private static let attributePattern = #"([A-Za-z_:][-A-Za-z0-9_:.]*)\s*=\s*(['"])(.*?)\2"#

    static func blocks(from raw: String) -> [ReleaseNotesBlock] {
        guard let paragraphRegex = try? NSRegularExpression(pattern: imageParagraphPattern) else {
            return markdownBlocks(raw)
        }

        var blocks: [ReleaseNotesBlock] = []
        var cursor = raw.startIndex
        let fullRange = NSRange(raw.startIndex..<raw.endIndex, in: raw)
        let matches = paragraphRegex.matches(in: raw, range: fullRange)

        for match in matches {
            guard let matchRange = Range(match.range, in: raw) else { continue }
            appendMarkdown(String(raw[cursor..<matchRange.lowerBound]), to: &blocks)

            if match.numberOfRanges > 1,
               let bodyRange = Range(match.range(at: 1), in: raw) {
                let images = extractImages(from: String(raw[bodyRange]))
                if images.isEmpty {
                    appendMarkdown(String(raw[matchRange]), to: &blocks)
                } else {
                    blocks.append(.imageGroup(images))
                }
            }

            cursor = matchRange.upperBound
        }

        appendMarkdown(String(raw[cursor..<raw.endIndex]), to: &blocks)
        return blocks.isEmpty ? markdownBlocks(raw) : blocks
    }

    private static func markdownBlocks(_ raw: String) -> [ReleaseNotesBlock] {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? [] : [.markdown(trimmed)]
    }

    private static func appendMarkdown(_ raw: String, to blocks: inout [ReleaseNotesBlock]) {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            blocks.append(.markdown(trimmed))
        }
    }

    private static func extractImages(from html: String) -> [ReleaseNotesImage] {
        guard let imageRegex = try? NSRegularExpression(pattern: imagePattern) else { return [] }
        let fullRange = NSRange(html.startIndex..<html.endIndex, in: html)
        return imageRegex.matches(in: html, range: fullRange).compactMap { match in
            guard match.numberOfRanges > 1,
                  let attrsRange = Range(match.range(at: 1), in: html)
            else { return nil }

            let attrs = attributes(from: String(html[attrsRange]))
            guard let src = attrs["src"],
                  let url = URL(string: decodeHTMLEntities(src))
            else { return nil }

            return ReleaseNotesImage(
                url: url,
                alt: attrs["alt"].map(decodeHTMLEntities) ?? ""
            )
        }
    }

    private static func attributes(from raw: String) -> [String: String] {
        guard let attrRegex = try? NSRegularExpression(pattern: attributePattern) else { return [:] }
        var attrs: [String: String] = [:]
        let fullRange = NSRange(raw.startIndex..<raw.endIndex, in: raw)
        for match in attrRegex.matches(in: raw, range: fullRange) {
            guard match.numberOfRanges > 3,
                  let keyRange = Range(match.range(at: 1), in: raw),
                  let valueRange = Range(match.range(at: 3), in: raw)
            else { continue }
            attrs[String(raw[keyRange]).lowercased()] = String(raw[valueRange])
        }
        return attrs
    }

    private static func decodeHTMLEntities(_ raw: String) -> String {
        guard let data = raw.data(using: .utf8),
              let decoded = try? NSAttributedString(
                data: data,
                options: [
                    .documentType: NSAttributedString.DocumentType.html,
                    .characterEncoding: String.Encoding.utf8.rawValue,
                ],
                documentAttributes: nil
              ).string
        else { return raw }
        return decoded
    }
}

private struct ReleaseNotesImageGroup: View {
    let images: [ReleaseNotesImage]

    @Environment(\.brTheme) private var theme

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            ForEach(images) { image in
                AsyncImage(url: image.url) { phase in
                    switch phase {
                    case .empty:
                        ProgressView()
                            .frame(maxWidth: .infinity, minHeight: 120)
                    case .success(let rendered):
                        rendered
                            .resizable()
                            .scaledToFit()
                            .accessibilityLabel(image.alt)
                    case .failure:
                        VStack(spacing: 8) {
                            Image(systemName: "photo")
                                .font(.system(size: 24, weight: .light))
                                .foregroundStyle(theme.textTertiary)
                            if !image.alt.isEmpty {
                                Text(image.alt)
                                    .font(.brText(11))
                                    .foregroundStyle(theme.textSecondary)
                                    .multilineTextAlignment(.center)
                            }
                        }
                        .frame(maxWidth: .infinity, minHeight: 120)
                    @unknown default:
                        EmptyView()
                    }
                }
                .frame(maxWidth: .infinity)
                .clipShape(RoundedRectangle(cornerRadius: 6))
                .overlay(
                    RoundedRectangle(cornerRadius: 6)
                        .stroke(theme.groupBorder.opacity(0.55), lineWidth: 1)
                )
            }
        }
        .frame(maxWidth: .infinity)
    }
}

// MARK: - Sidebar

/// The left rail: brand, the screens in four groups, and the server's state at the foot.
/// Dark in both appearances, so the content beside it is what changes with the theme.
private struct BrandSidebar: View {
    @Binding var selection: AppSection?

    @Environment(\.brTheme) private var theme
    @Environment(AppServices.self) private var services

    private static let groups: [(title: String, sections: [AppSection])] = [
        (String(localized: "sidebar.group.server", defaultValue: "Server",
                comment: "Sidebar group heading for server-related screens"),
         [.status, .server, .logs, .appearance]),
        (String(localized: "sidebar.group.models", defaultValue: "Models",
                comment: "Sidebar group heading for models/downloads/quant screens"),
         [.models, .downloads, .integrations]),
        (String(localized: "sidebar.group.benchmark", defaultValue: "Benchmark",
                comment: "Sidebar group heading for accuracy + throughput bench screens"),
         [.throughputBench, .contextBench]),
        (String(localized: "sidebar.group.general", defaultValue: "General",
                comment: "Sidebar group heading for the about/integrations/logs screens"),
         [.safety, .about]),
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 10) {
                Image("AppLogo")
                    .resizable()
                    .interpolation(.high)
                    .frame(width: 38, height: 38)
                VStack(alignment: .leading, spacing: 0) {
                    Text(verbatim: "BigRabbit")
                        .font(.brDisplay(16, weight: .bold))
                        .foregroundStyle(.white)
                    Text(String(localized: "sidebar.brand.sub", defaultValue: "for Mac",
                                comment: "Small line under the BigRabbit name in the sidebar"))
                        .font(.brText(10.5, weight: .medium))
                        .foregroundStyle(Color.white(0.55))
                }
            }
            .padding(.horizontal, 14)
            .padding(.top, 14)
            .padding(.bottom, 12)

            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    ForEach(Self.groups, id: \.title) { group in
                        VStack(alignment: .leading, spacing: 2) {
                            Text(group.title)
                                .font(.brText(10, weight: .semibold))
                                .kerning(0.8)
                                .textCase(.uppercase)
                                .foregroundStyle(Color.white(0.42))
                                .padding(.horizontal, 10)
                                .padding(.bottom, 3)
                            ForEach(group.sections) { section in
                                SidebarItem(section: section, isSelected: selection == section) {
                                    selection = section
                                }
                            }
                        }
                    }
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
            }
            .scrollIndicators(.never)

            ServerBadge(state: services.serverState, port: services.config.port)
                .padding(10)
        }
        .frame(width: 204)
        .frame(maxHeight: .infinity)
        .background(
            LinearGradient(
                colors: [theme.sidebarBg, theme.sidebarBg.opacity(0.94), BRTheme.brandDeep.opacity(theme.isDark ? 0.35 : 0.85)],
                startPoint: .top, endPoint: .bottom
            )
            .background(theme.sidebarBg)
        )
        .overlay(alignment: .trailing) {
            Rectangle().fill(theme.sidebarBorder).frame(width: 1)
        }
    }
}

private struct SidebarItem: View {
    let section: AppSection
    let isSelected: Bool
    let action: () -> Void

    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 9) {
                Image(systemName: section.symbol)
                    .font(.system(size: 12.5, weight: .medium))
                    .frame(width: 18)
                    .foregroundStyle(isSelected ? Color.white : Color.white(0.62))
                Text(section.title)
                    .font(.brText(12.5, weight: isSelected ? .semibold : .regular))
                    .foregroundStyle(isSelected ? Color.white : Color.white(0.80))
                    .lineLimit(1)
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6.5)
            .background(
                RoundedRectangle(cornerRadius: 9, style: .continuous)
                    .fill(isSelected ? Color.white(0.16) : (hovering ? Color.white(0.07) : .clear))
            )
            .overlay(alignment: .leading) {
                if isSelected {
                    Capsule().fill(BRTheme.brandVioletDark).frame(width: 3, height: 15).offset(x: -1)
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }
}

/// The server's state where it is always in view.
private struct ServerBadge: View {
    let state: ServerProcess.State
    let port: Int

    private var running: Bool { state.isRunningLike }

    var body: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(running ? Color(rgb24: 0x4AD69A) : Color.white(0.35))
                .frame(width: 7, height: 7)
            VStack(alignment: .leading, spacing: 1) {
                Text(running
                     ? String(localized: "sidebar.server.running", defaultValue: "Server running",
                              comment: "Sidebar footer when the server is up")
                     : String(localized: "sidebar.server.stopped", defaultValue: "Server stopped",
                              comment: "Sidebar footer when the server is down"))
                    .font(.brText(11.5, weight: .semibold))
                    .foregroundStyle(.white)
                Text(verbatim: "127.0.0.1:\(port)")
                    .font(.brMono(10))
                    .foregroundStyle(Color.white(0.55))
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(RoundedRectangle(cornerRadius: 11, style: .continuous).fill(Color.white(0.08)))
    }
}

// MARK: - Detail scaffold

/// Wraps the per-section view with the design's toolbar title + scroll body.
/// Mirrors `ContentArea` from the design (br-components.jsx:250-292):
/// 42 pt toolbar, 720 pt max content width, 20/28/36 pt padding.
private struct ContentScaffold<Content: View>: View {
    let section: AppSection
    let detailTitle: String?
    @ViewBuilder var content: () -> Content

    @Environment(\.brTheme) private var theme

    private var titleText: String { detailTitle ?? section.title }

    var body: some View {
        Group {
            if section.fillsContentArea {
                VStack(alignment: .leading, spacing: 0) {
                    PageHeader(title: titleText, tagline: detailTitle == nil ? section.tagline : nil)
                    content()
                        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                }
                .frame(maxWidth: 760, alignment: .topLeading)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                .padding(.bottom, 18)
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 0) {
                        PageHeader(title: titleText, tagline: detailTitle == nil ? section.tagline : nil)
                        content()
                    }
                    // Title and cards share one max-width frame, so they share a left edge.
                    .frame(maxWidth: 760, alignment: .topLeading)
                    .frame(maxWidth: .infinity, alignment: .top)
                    .padding(.bottom, 36)
                }
                .scrollContentBackground(.hidden)
            }
        }
        .navigationTitle(titleText)
        .modifier(ToolbarHeightKeeper())
        .background(
            // A wash of the brand colours behind the cards: barely there, and it is what
            // keeps the canvas from reading as a flat system grey.
            LinearGradient(colors: [theme.desktopWashTopLeft, .clear, theme.desktopWashBottomRight],
                           startPoint: .topLeading, endPoint: .bottomTrailing)
                .background(theme.windowBg)
        )
    }
}

/// The screen's name, large, with one line saying what it is for.
private struct PageHeader: View {
    let title: String
    let tagline: String?

    @Environment(\.brTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.brDisplay(24, weight: .bold))
                .foregroundStyle(theme.text)
                .lineLimit(1)
                .truncationMode(.middle)
            if let tagline {
                Text(tagline)
                    .font(.brText(12.5))
                    .foregroundStyle(theme.textSecondary)
            }
        }
        .padding(.horizontal, 18)
        .padding(.top, 14)
        .padding(.bottom, 4)
    }
}

/// macOS collapses the unified toolbar to a compact title bar on panes
/// that contribute no toolbar items. With the sidebar toggle removed,
/// only screens with their own items (Logs, Model Settings) kept the
/// full-height bar — so every screen contributes an invisible item to
/// keep the height uniform. On macOS 26 the Liquid Glass capsule that
/// toolbars draw around every item must be hidden explicitly, or the
/// invisible item shows up as a small vertical bar.
private struct ToolbarHeightKeeper: ViewModifier {
    func body(content: Content) -> some View {
        if #available(macOS 26.0, *) {
            content.toolbar {
                ToolbarItem {
                    Color.clear.frame(width: 1, height: 1)
                }
                .sharedBackgroundVisibility(.hidden)
            }
        } else {
            content.toolbar {
                ToolbarItem {
                    Color.clear.frame(width: 1, height: 1)
                }
            }
        }
    }
}

#Preview("AppView — light") {
    AppView()
        .frame(width: 1140, height: 760)
        .preferredColorScheme(.light)
}

#Preview("AppView — dark") {
    AppView()
        .frame(width: 1140, height: 760)
        .preferredColorScheme(.dark)
}
