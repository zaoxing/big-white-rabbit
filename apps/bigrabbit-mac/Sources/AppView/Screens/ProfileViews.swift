// Visual components used by the per-model settings screen:
//
//   • ProfileGroup        — chip row labelled by scope
//   • ProfileEditorBanner — what is loaded in the editor and what can be saved
//   • SaveAsPopover       — inline name field for "Save as new"
//   • ProfileDetailCard   — one profile's values and its "Expose as model" switch
//
// The view model lives elsewhere; this file is render-only.

import SwiftUI

// MARK: - Scope colors / labels

enum ProfileScopeMeta {
    static func color(_ scope: ProfileScope, theme: BRTheme) -> Color {
        switch scope {
        case .preset: return theme.amberDot
        case .model:  return theme.blueDot
        }
    }

    static func label(_ scope: ProfileScope) -> String {
        switch scope {
        case .preset: return String(localized: "profile.scope.preset",
                                    defaultValue: "Preset",
                                    comment: "Scope label for shipped preset profiles in Profiles tab")
        case .model:  return String(localized: "profile.scope.model",
                                    defaultValue: "Model",
                                    comment: "Scope label for per-model profiles")
        }
    }
}

// MARK: - ProfileGroup

/// One chip row, scoped to preset or model. The chip whose values are in
/// the editor renders in scope color; once the editor has unsaved changes
/// that chip keeps a dashed scope-color border instead; the chip whose card
/// is showing gets a 1px primary-text border.
struct ProfileGroup: View {
    let scope: ProfileScope
    let label: String
    let names: [String]
    /// Profile loaded in the editor with no unsaved changes (or nil).
    let loadedName: String?
    /// Profile the unsaved edits started from (or nil).
    let basedOnName: String?
    /// Chip whose detail card is showing.
    let previewName: String?

    let onSelect: (String) -> Void
    /// Optional inline-rename callback. When provided, double-clicking a
    /// chip swaps its label for a `TextField`; Enter commits via
    /// `(originalName, newName)`. Pass nil for read-only groups (presets).
    var onRename: ((String, String) -> Void)? = nil

    @Environment(\.brTheme) private var theme
    @State private var renamingName: String? = nil
    @State private var renameText: String = ""
    @FocusState private var renameFieldFocused: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            header
            chipRow
        }
        .padding(.horizontal, 14)
        .padding(.bottom, 12)
    }

    @ViewBuilder
    private var header: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(ProfileScopeMeta.color(scope, theme: theme))
                .frame(width: 6, height: 6)
            Text(label)
                .font(.brText(10.5, weight: .heavy))
                .kerning(0.7)
                .textCase(.uppercase)
                .foregroundStyle(theme.textSecondary)
            Spacer(minLength: 8)
        }
        .padding(.horizontal, 2)
    }

    @ViewBuilder
    private var chipRow: some View {
        let metaColor = ProfileScopeMeta.color(scope, theme: theme)
        Group {
            if names.isEmpty {
                Text(String(localized: "profile.group.empty",
                            defaultValue: "No \(ProfileScopeMeta.label(scope).lowercased()) profiles yet.",
                            comment: "Placeholder text in an empty profile chip group; placeholder is the lowercased scope name"))
                    .font(.brText(11.5))
                    .foregroundStyle(theme.textTertiary)
                    .padding(.vertical, 10)
                    .padding(.horizontal, 12)
            } else {
                FlowLayout(spacing: 6) {
                    ForEach(names, id: \.self) { name in
                        chip(name: name, metaColor: metaColor)
                    }
                }
                .padding(.vertical, 8)
                .padding(.horizontal, 10)
            }
        }
        // The chip row needs to span its container's width so FlowLayout
        // receives a definite width proposal — without this the layout's
        // two passes (sizeThatFits with .unspecified, then placeSubviews
        // with the parent's bounds) disagree on wrap count and chips
        // overflow into the next group's header.
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(theme.groupBg)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(theme.groupBorder, lineWidth: 0.5)
        )
    }

    @ViewBuilder
    private func chip(name: String, metaColor: Color) -> some View {
        let isLoaded = (loadedName == name)
        let isBase = (basedOnName == name)
        let isPreviewed = (previewName == name)
        let isEditing = (renamingName == name)
        HStack(spacing: 5) {
            if isLoaded && !isEditing {
                Image(systemName: "checkmark")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundStyle(.white)
            }
            if isEditing {
                TextField("", text: $renameText)
                    .textFieldStyle(.plain)
                    .font(.brText(12, weight: .medium))
                    .foregroundStyle(isLoaded ? .white : theme.text)
                    .fixedSize(horizontal: true, vertical: false)
                    .focused($renameFieldFocused)
                    .onSubmit { commitRename(original: name) }
                    .onExitCommand { renamingName = nil }
                    .onChange(of: renameFieldFocused) { _, focused in
                        // Commit on focus loss (click outside / tab away)
                        // — same validation path as Enter. `commitRename`
                        // clears `renamingName` before returning, so this
                        // guard prevents a double-fire on a clean Enter.
                        // Escape cancels via `.onExitCommand`, which nils
                        // `renamingName` before focus loss reaches here.
                        if !focused && renamingName == name {
                            commitRename(original: name)
                        }
                    }
            } else {
                Text(name)
                    .font(.brText(12, weight: .medium))
                    .foregroundStyle(isLoaded ? .white : theme.text)
            }
        }
        .padding(.horizontal, 11)
        .frame(height: 26)
        .background(
            Capsule().fill(
                isLoaded
                    ? metaColor
                    : (isPreviewed ? theme.selBg : theme.codeBg)
            )
        )
        .overlay(
            Capsule().strokeBorder(
                isLoaded ? Color.clear
                    : (isPreviewed ? theme.text
                        : (isBase ? metaColor.opacity(0.6) : theme.inputBorder)),
                style: StrokeStyle(
                    lineWidth: isPreviewed ? 1 : 0.5,
                    dash: (isBase && !isLoaded && !isPreviewed) ? [3, 2] : []
                )
            )
        )
        .contentShape(Capsule())
        .gesture(
            // ExclusiveGesture(first, second): the double-tap is tried
            // first; if it succeeds the single-tap doesn't fire. Without
            // this, double-clicking a chip would briefly flash the
            // preview before entering rename mode.
            ExclusiveGesture(
                TapGesture(count: 2).onEnded {
                    guard onRename != nil, !isEditing else { return }
                    startRename(name)
                },
                TapGesture(count: 1).onEnded {
                    guard !isEditing else { return }
                    onSelect(name)
                }
            )
        )
        .help(onRename == nil
              ? ""
              : String(localized: "profile.group.chip.rename_help",
                       defaultValue: "Double-click to rename",
                       comment: "Tooltip on a model profile chip explaining how to rename it"))
    }

    private func startRename(_ name: String) {
        renamingName = name
        renameText = name
        // Focus on the next runloop tick so the @FocusState observer sees
        // the TextField after it's been mounted into the hierarchy.
        DispatchQueue.main.async { renameFieldFocused = true }
    }

    private func commitRename(original: String) {
        let trimmed = renameText.trimmingCharacters(in: .whitespacesAndNewlines)
        // Always exit rename mode — validation failures silently revert
        // to the original name without an error banner.
        defer { renamingName = nil }
        guard !trimmed.isEmpty,
              trimmed != original,
              !names.contains(trimmed),
              isValidProfileName(trimmed)
        else { return }
        onRename?(original, trimmed)
    }
}

/// Mirror of the server's profile-name rule (`_NAME_RE` in
/// `bigrabbit/server/profiles.py`). Pre-checking client-side avoids a doomed
/// round-trip; the server stays the authority.
func isValidProfileName(_ s: String) -> Bool {
    s.range(of: #"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"#, options: .regularExpression) != nil
}

// MARK: - ProfileEditorBanner

/// Banner above the chip groups (full) or above the Basic fields (slim):
/// what is loaded in the editor, the model id a client has to request for
/// it, and the save actions while there are unsaved changes.
struct ProfileEditorBanner: View {
    let state: ProfileEditorState
    let isSlim: Bool
    /// Exposure of the loaded profile; only read in the `.loaded` state.
    var exposed: Bool = false
    var exposedModelId: String? = nil

    let onUpdateBasedOn: (() -> Void)?
    let onSaveAsNew: (() -> Void)?
    let onDiscard: (() -> Void)?

    @Environment(\.brTheme) private var theme

    var body: some View {
        HStack(spacing: 12) {
            Circle()
                .fill(dotColor)
                .frame(width: 8, height: 8)
            VStack(alignment: .leading, spacing: 2) {
                Text(titleText)
                    .font(.brText(13.5, weight: .semibold))
                    .foregroundStyle(theme.text)
                Text(subtitleText)
                    .font(.brText(11.5))
                    .foregroundStyle(theme.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            }
            Spacer(minLength: 8)
            actions
        }
        .padding(.horizontal, isSlim ? 12 : 14)
        .padding(.vertical, isSlim ? 10 : 12)
        .background(bannerBackground)
        .overlay(
            RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous)
                .strokeBorder(bannerBorder, lineWidth: 0.5)
        )
        .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
        .padding(.horizontal, 14)
        .padding(.bottom, 12)
    }

    private var dotColor: Color {
        switch state {
        case .unsaved: return theme.amberDot
        case .loaded:  return exposed ? theme.greenDot : theme.textTertiary
        case .empty:   return theme.textTertiary
        }
    }

    private var titleText: String {
        switch state {
        case .unsaved:
            return String(localized: "profile.banner.unsaved.title",
                          defaultValue: "Unsaved changes",
                          comment: "Profile banner title when the editor has unsaved edits")
        case .loaded(let name):
            return name
        case .empty:
            return String(localized: "profile.banner.empty.title",
                          defaultValue: "No profile loaded",
                          comment: "Profile banner title when no profile is loaded in the editor")
        }
    }

    private var subtitleText: String {
        switch state {
        case .unsaved(let basedOn):
            if let basedOn {
                return String(localized: "profile.banner.unsaved.subtitle.based_on",
                              defaultValue: "Based on \(basedOn). Nothing changes on the server until you save.",
                              comment: "Profile banner subtitle for unsaved edits that started from a profile; placeholder is the profile name")
            }
            return String(localized: "profile.banner.unsaved.subtitle.new",
                          defaultValue: "Not saved yet. Save as a profile for these values to take effect.",
                          comment: "Profile banner subtitle for unsaved edits with no base profile")
        case .loaded:
            if exposed, let exposedModelId {
                return String(localized: "profile.banner.loaded.subtitle.exposed",
                              defaultValue: "Served as \(exposedModelId). Clients request this model id to use these values.",
                              comment: "Profile banner subtitle for an exposed profile; placeholder is the model id clients request")
            }
            return String(localized: "profile.banner.loaded.subtitle.hidden",
                          defaultValue: "Not exposed as a model, so it has no effect. Turn on Expose as model on the Profiles tab.",
                          comment: "Profile banner subtitle for a profile that is not exposed as a model")
        case .empty:
            return String(localized: "profile.banner.empty.subtitle",
                          defaultValue: "Set values on the Basic tab and save them as a profile, or pick a profile to edit.",
                          comment: "Profile banner subtitle when nothing is loaded in the editor")
        }
    }

    @ViewBuilder
    private var actions: some View {
        HStack(spacing: 6) {
            if case .unsaved(let basedOn) = state {
                if let basedOn, let onUpdateBasedOn {
                    Button(String(localized: "profile.banner.action.update_based_on",
                                  defaultValue: "Update \(basedOn)",
                                  comment: "Profile banner action to overwrite the base profile with working edits; placeholder is the base profile's name")) { onUpdateBasedOn() }
                        .buttonStyle(.br(.normal, size: .small))
                }
                if let onSaveAsNew {
                    Button(String(localized: "profile.banner.action.save_as_new",
                                  defaultValue: "Save as new",
                                  comment: "Profile banner action that saves working edits as a new profile")) { onSaveAsNew() }
                        .buttonStyle(.br(.primary, size: .small))
                }
                if let onDiscard {
                    Button(String(localized: "profile.banner.action.discard",
                                  defaultValue: "Discard",
                                  comment: "Profile banner action that discards working edits when there's no base profile")) { onDiscard() }
                        .buttonStyle(.br(.plain, size: .small))
                }
            }
        }
    }

    @ViewBuilder
    private var bannerBackground: some View {
        switch state {
        case .unsaved:
            theme.amberDot.opacity(theme.isDark ? 0.08 : 0.07)
        case .loaded, .empty:
            theme.groupBg
        }
    }

    private var bannerBorder: Color {
        switch state {
        case .unsaved:         return theme.amberDot.opacity(theme.isDark ? 0.28 : 0.35)
        case .loaded, .empty:  return theme.groupBorder
        }
    }
}

// MARK: - SaveAsPopover

/// Inline name field for "Save as new". Shows the model id the new profile
/// will be served under, because that id is what a client has to request.
struct SaveAsPopover: View {
    @Binding var name: String
    /// Base model id; the exposed id is `<modelID>:<name>`.
    let modelID: String
    let onCommit: () -> Void
    let onCancel: () -> Void

    @Environment(\.brTheme) private var theme
    @FocusState private var nameFocused: Bool

    private var trimmedName: String { name.trimmingCharacters(in: .whitespaces) }
    private var nameIsValid: Bool { isValidProfileName(trimmedName) }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                Text(String(localized: "profile.save_as.title",
                            defaultValue: "Save current profile as",
                            comment: "Lead label inside the Save-as popover for naming a new profile"))
                    .font(.brText(12, weight: .medium))
                    .foregroundStyle(theme.textSecondary)
                TextInput(text: $name,
                          placeholder: String(localized: "profile.save_as.name.placeholder",
                                              defaultValue: "profile-name",
                                              comment: "Placeholder text inside the new-profile name field"),
                          mono: true)
                    .frame(maxWidth: .infinity)
                    .focused($nameFocused)
                    .onSubmit { if nameIsValid { onCommit() } }
                Button(String(localized: "common.cancel",
                              defaultValue: "Cancel",
                              comment: "Generic Cancel button label")) { onCancel() }
                    .buttonStyle(.br(.normal, size: .small))
                Button(String(localized: "common.save",
                              defaultValue: "Save",
                              comment: "Generic Save button label")) { onCommit() }
                    .buttonStyle(.br(.primary, size: .small))
                    .disabled(!nameIsValid)
            }
            Text(hintText)
                .font(.brText(11))
                .foregroundStyle(theme.textTertiary)
                .fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled)
        }
        .padding(12)
        .background(theme.groupBg)
        .overlay(
            RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous)
                .strokeBorder(theme.groupBorder, lineWidth: 0.5)
        )
        .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
        .padding(.horizontal, 14)
        .padding(.bottom, 12)
        .onAppear { nameFocused = true }
    }

    private var hintText: String {
        if trimmedName.isEmpty || nameIsValid {
            let shown = trimmedName.isEmpty ? "…" : trimmedName
            return String(localized: "profile.save_as.model_id_hint",
                          defaultValue: "It will be served as \(modelID):\(shown). Clients request that model id to use these values.",
                          comment: "Hint under the new-profile name field; placeholders are the base model id and the profile name")
        }
        return String(localized: "profile.save_as.name.invalid",
                      defaultValue: "Use letters, digits, dot, dash or underscore, starting with a letter or digit (64 characters at most).",
                      comment: "Hint under the new-profile name field when the name is not a valid profile name")
    }
}

// MARK: - ProfileDetailCard

/// One profile's values: sampling meters, the max-tokens cap, and for a
/// model profile the "Expose as model" switch with the model id it is
/// served under.
struct ProfileDetailCard: View {
    let name: String
    let scope: ProfileScope
    /// Line under the name. Nil uses a default for the scope.
    var subtitle: String? = nil
    let settings: [String: AnyCodable]
    /// True when this profile's values are the ones in the editor.
    let isLoaded: Bool
    /// True while the editor has unsaved changes.
    let hasWorking: Bool

    // nil means the action isn't relevant for this card.
    var onUse: (() -> Void)? = nil
    var onUpdateFromWorking: (() -> Void)? = nil
    var onDelete: (() -> Void)? = nil
    var onClosePreview: (() -> Void)? = nil
    /// Server `expose_as_model` state. Only meaningful when
    /// `onToggleExpose` is wired (model profiles).
    var exposeAsModel: Bool = false
    /// API model id (`<base-model>:<profile-name>`) the profile serves under.
    var exposedModelId: String? = nil
    /// Non-nil renders the "Expose as model" switch; the callback receives
    /// the requested state. Pass nil for presets.
    var onToggleExpose: ((Bool) -> Void)? = nil

    @Environment(\.brTheme) private var theme

    private var scopeColor: Color { ProfileScopeMeta.color(scope, theme: theme) }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            header
            exposeRow
            sections
        }
        .padding(14)
        .background(theme.groupBg)
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(theme.groupBorder, lineWidth: 0.5)
        )
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        .padding(.horizontal, 14)
        .padding(.bottom, 14)
    }

    @ViewBuilder
    private var header: some View {
        HStack(spacing: 12) {
            iconBox
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    Text(name)
                        .font(.brText(16, weight: .semibold))
                        .foregroundStyle(theme.text)
                    if isLoaded {
                        badge(text: String(localized: "profile.detail.badge.in_editor",
                                           defaultValue: "IN EDITOR",
                                           comment: "Badge on the profile detail card when this profile's values are loaded in the editor fields"),
                              fg: theme.textSecondary, bg: .clear,
                              border: theme.inputBorder)
                    }
                }
                HStack(spacing: 6) {
                    Circle()
                        .fill(scopeColor)
                        .frame(width: 6, height: 6)
                    Text(subtitle ?? defaultSubtitle)
                        .font(.brText(11))
                        .foregroundStyle(theme.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 8)
            HStack(spacing: 6) {
                if let onClosePreview {
                    Button(String(localized: "profile.detail.action.done",
                                  defaultValue: "Done",
                                  comment: "Profile detail card button that closes the preview overlay")) { onClosePreview() }
                        .buttonStyle(.br(.plain, size: .small))
                }
                if hasWorking, let onUpdateFromWorking {
                    Button(String(localized: "profile.detail.action.update_with_working",
                                  defaultValue: "Update with working",
                                  comment: "Profile detail card button that writes the current working edits into this named profile")) { onUpdateFromWorking() }
                        .buttonStyle(.br(.normal, size: .small))
                }
                if let onUse {
                    Button(String(localized: "profile.detail.action.use_values",
                                  defaultValue: "Use these values",
                                  comment: "Preset detail card button that copies the preset's values into the editor fields")) { onUse() }
                        .buttonStyle(.br(.primary, size: .small))
                }
                if let onDelete {
                    Button {
                        onDelete()
                    } label: {
                        Image(systemName: "trash")
                            .font(.system(size: 12))
                            .foregroundStyle(theme.redDot)
                    }
                    .buttonStyle(.br(.plain, size: .small))
                    .help(String(localized: "profile.detail.action.delete.help",
                                 defaultValue: "Delete profile",
                                 comment: "Tooltip on the trash button that deletes a model profile"))
                }
            }
        }
    }

    @ViewBuilder
    private var iconBox: some View {
        RoundedRectangle(cornerRadius: 10, style: .continuous)
            .fill(isLoaded ? scopeColor : theme.codeBg)
            .frame(width: 36, height: 36)
            .overlay(
                Image(systemName: scope == .preset ? "square.stack" : "cpu")
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(isLoaded ? .white : theme.textSecondary)
            )
    }

    private var defaultSubtitle: String {
        switch scope {
        case .preset:
            return String(localized: "profile.detail.subtitle.preset",
                          defaultValue: "Preset",
                          comment: "Profile detail card subtitle for a bundled preset with no description")
        case .model:
            return String(localized: "profile.detail.subtitle.model",
                          defaultValue: "Model profile",
                          comment: "Profile detail card subtitle for a per-model profile")
        }
    }

    @ViewBuilder
    private var sections: some View {
        let s = settings
        let meters: [(String, Double?, Double, Double, String)] = [
            (String(localized: "profile.detail.sampling.temperature",
                    defaultValue: "Temperature",
                    comment: "Sampling meter label: temperature"),
             doubleOf(s[ProfileSettingsKey.temperature]), 0, 2, "%.2f"),
            (String(localized: "profile.detail.sampling.top_p",
                    defaultValue: "Top P",
                    comment: "Sampling meter label: top-p"),
             doubleOf(s[ProfileSettingsKey.topP]), 0, 1, "%.2f"),
            (String(localized: "profile.detail.sampling.top_k",
                    defaultValue: "Top K",
                    comment: "Sampling meter label: top-k"),
             doubleOf(s[ProfileSettingsKey.topK]), 0, 100, "%.0f"),
        ].filter { $0.1 != nil }
        let maxTokens = intOf(s[ProfileSettingsKey.maxTokens])

        VStack(alignment: .leading, spacing: 14) {
            if meters.isEmpty && maxTokens == nil {
                Text(String(localized: "profile.detail.empty",
                            defaultValue: "This profile doesn't override any settings.",
                            comment: "Placeholder text in the profile detail card when no settings are set"))
                    .font(.brText(12))
                    .foregroundStyle(theme.textTertiary)
                    .frame(maxWidth: .infinity, alignment: .center)
                    .padding(.vertical, 10)
            } else {
                sectionTitle(String(localized: "profile.detail.section.sampling",
                                    defaultValue: "Sampling",
                                    comment: "Profile detail card section header for sampler-related fields"))
                HStack(alignment: .top, spacing: 18) {
                    ForEach(Array(meters.enumerated()), id: \.offset) { _, e in
                        meter(label: e.0, value: e.1!, min: e.2, max: e.3, fmt: e.4)
                    }
                    if let maxTokens {
                        stat(label: String(localized: "profile.detail.capacity.max_tokens",
                                           defaultValue: "Max Tokens",
                                           comment: "Capacity stat label: max output tokens"),
                             value: String(localized: "profile.detail.capacity.tokens.raw",
                                           defaultValue: "\(maxTokens) tk",
                                           comment: "Raw token count for max tokens; placeholder is the integer count"))
                    }
                }
            }
        }
    }

    /// "Expose as model" switch. While on, the profile serves as its own
    /// model id on /v1/models and its values fill what a request leaves
    /// unset. That is the only way a profile reaches inference, so the id
    /// and the rule are spelled out here.
    @ViewBuilder
    private var exposeRow: some View {
        if let onToggleExpose {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Toggle(isOn: Binding(
                        get: { exposeAsModel },
                        set: { onToggleExpose($0) }
                    )) {
                        Text(String(localized: "profile.detail.expose_as_model",
                                    defaultValue: "Expose as model",
                                    comment: "Toggle on the profile detail card that publishes the profile as its own model ID"))
                            .font(.brText(11.5, weight: .medium))
                            .foregroundStyle(theme.textSecondary)
                    }
                    .toggleStyle(.switch)
                    // Same switch size as `RowSwitch` so every switch in the
                    // app reads as one control.
                    .controlSize(.small)
                    if exposeAsModel, let exposedModelId {
                        Text(exposedModelId)
                            .font(.brMono(11))
                            .foregroundStyle(theme.text)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .textSelection(.enabled)
                        CopyIconButton(value: exposedModelId)
                    }
                    Spacer(minLength: 0)
                }
                Text(exposeAsModel
                     ? String(localized: "profile.detail.expose_as_model.on_hint",
                              defaultValue: "Clients must request this model id to use the profile. Its values apply only where the request leaves them unset.",
                              comment: "Explanation under the expose-as-model toggle while it is on")
                     : String(localized: "profile.detail.expose_as_model.off_hint",
                              defaultValue: "Off: the profile is stored but has no effect on any request.",
                              comment: "Explanation under the expose-as-model toggle while it is off"))
                    .font(.brText(10.5))
                    .foregroundStyle(theme.textTertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    @ViewBuilder
    private func sectionTitle(_ s: String) -> some View {
        Text(s)
            .font(.brText(10, weight: .heavy))
            .kerning(0.9)
            .textCase(.uppercase)
            .foregroundStyle(theme.textTertiary)
            .padding(.bottom, 2)
    }

    @ViewBuilder
    private func meter(label: String, value: Double, min minV: Double, max maxV: Double, fmt: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(alignment: .firstTextBaseline) {
                Text(label)
                    .font(.brText(10.5, weight: .heavy))
                    .kerning(0.6)
                    .textCase(.uppercase)
                    .foregroundStyle(theme.textSecondary)
                Spacer(minLength: 4)
                Text(String(format: fmt, value))
                    .font(.brMono(12.5, weight: .semibold))
                    .foregroundStyle(theme.text)
            }
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2, style: .continuous)
                        .fill(theme.text.opacity(theme.isDark ? 0.07 : 0.06))
                    let raw = (value - minV) / Swift.max(0.001, maxV - minV)
                    let pct = Swift.max(0, Swift.min(1, raw))
                    RoundedRectangle(cornerRadius: 2, style: .continuous)
                        .fill(theme.accent)
                        .frame(width: geo.size.width * pct)
                }
            }
            .frame(height: 4)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder
    private func stat(label: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(label)
                .font(.brText(10.5, weight: .heavy))
                .kerning(0.6)
                .textCase(.uppercase)
                .foregroundStyle(theme.textSecondary)
            Text(value)
                .font(.brMono(14, weight: .semibold))
                .foregroundStyle(theme.text)
                .lineLimit(1)
                .truncationMode(.tail)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder
    private func badge(text: String, fg: Color, bg: Color, border: Color? = nil) -> some View {
        Text(text)
            .font(.brText(9.5, weight: .heavy))
            .kerning(0.7)
            .foregroundStyle(fg)
            .padding(.horizontal, 6).padding(.vertical, 2)
            .background(bg)
            .overlay(
                RoundedRectangle(cornerRadius: 4, style: .continuous)
                    .strokeBorder(border ?? .clear, lineWidth: border == nil ? 0 : 0.5)
            )
            .clipShape(RoundedRectangle(cornerRadius: 4, style: .continuous))
    }
}

// MARK: - Helpers (settings dict reads)

private func doubleOf(_ v: AnyCodable?) -> Double? {
    guard let v else { return nil }
    if let d = v.value as? Double { return d }
    if let i = v.value as? Int { return Double(i) }
    return nil
}

private func intOf(_ v: AnyCodable?) -> Int? {
    guard let v else { return nil }
    if let i = v.value as? Int { return i }
    if let d = v.value as? Double { return Int(d) }
    return nil
}

// MARK: - FlowLayout (chip wrapping)

/// Wrapping chip layout. `arrange` is the single source of truth for
/// both passes (`sizeThatFits` and `placeSubviews`) so the reported size
/// and the actual placement always agree — even when SwiftUI calls the
/// sizing pass with an unspecified proposal before the real bounds are
/// known.
struct FlowLayout: Layout {
    let spacing: CGFloat

    init(spacing: CGFloat = 6) { self.spacing = spacing }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let containerWidth = proposal.width ?? .greatestFiniteMagnitude
        return arrange(containerWidth: containerWidth, subviews: subviews).size
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let result = arrange(containerWidth: bounds.width, subviews: subviews)
        for (i, frame) in result.frames.enumerated() {
            subviews[i].place(
                at: CGPoint(x: bounds.minX + frame.origin.x, y: bounds.minY + frame.origin.y),
                proposal: ProposedViewSize(frame.size)
            )
        }
    }

    private struct Arrangement {
        let size: CGSize
        let frames: [CGRect]
    }

    private func arrange(containerWidth: CGFloat, subviews: Subviews) -> Arrangement {
        var frames: [CGRect] = []
        frames.reserveCapacity(subviews.count)
        var x: CGFloat = 0
        var y: CGFloat = 0
        var rowH: CGFloat = 0
        var maxRowEnd: CGFloat = 0

        for sub in subviews {
            let size = sub.sizeThatFits(.unspecified)
            // Wrap when this chip doesn't fit *and* there's at least one
            // chip already on the current row. The leading-edge check
            // prevents an infinite-width single chip from being thrown
            // off the layout.
            if x > 0 && x + size.width > containerWidth {
                y += rowH + spacing
                x = 0
                rowH = 0
            }
            frames.append(CGRect(origin: CGPoint(x: x, y: y), size: size))
            x += size.width + spacing
            rowH = max(rowH, size.height)
            maxRowEnd = max(maxRowEnd, x - spacing)
        }
        return Arrangement(
            size: CGSize(width: maxRowEnd, height: y + rowH),
            frames: frames
        )
    }
}
