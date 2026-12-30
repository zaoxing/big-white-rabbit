// Per-model settings, drilled into from ModelsScreen via the chevron.
//
// The server keeps no per-model settings record, so nothing here writes to
// the base model. What works is a per-model profile exposed as a model:
// when a client requests `<model>:<profile>`, the profile's sampling values
// fill whatever the request left unset. The screen is built around that:
//
//   • Profiles — the model's profiles (preview, rename, delete, expose as
//                a model) and the bundled presets to start from
//   • Basic    — the four values an exposed profile applies: max tokens,
//                temperature, top_p, top_k
//
// Edits stay in the editor until "Save as new" or "Update"; a new profile
// is exposed from the start and the screen shows the model id to request.

import SwiftUI

struct ModelSettingsScreen: View {
    let modelID: String

    @Environment(AppServices.self) private var services
    @State private var vm = ModelSettingsScreenVM()

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Header(model: vm.model)

            SectionPicker(selection: $vm.section)

            switch vm.section {
            case .profiles:
                ProfilesTab(
                    vm: vm,
                    presets: services.presetBundle.entries,
                    client: services.client
                )
            case .basic:
                BasicTab(vm: vm, client: services.client)
            }

            FooterBar(error: vm.lastError)
        }
        .toolbar {
            ToolbarItem(placement: .navigation) {
                backButton
            }
        }
        .task(id: modelID) { await vm.load(modelID: modelID, client: services.client) }
    }

    @ViewBuilder
    private var backButton: some View {
        Button {
            services.modelDetailID = nil
        } label: {
            Label(String(localized: "settings.header.back_to_models",
                         defaultValue: "Back to Models",
                         comment: "Back button label at the top of the per-model settings screen"),
                  systemImage: "chevron.left")
                .labelStyle(.iconOnly)
        }
    }
}

// MARK: - Header

private struct Header: View {
    let model: ModelDTO?
    @Environment(\.brTheme) private var theme

    var body: some View {
        HStack(spacing: 12) {
            Squircle(systemSymbol: "cpu", size: 44, gradient: SquircleGradient.models)
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 4) {
                    Text(model?.displayTitle ?? "—")
                        .font(.brText(17, weight: .semibold))
                        .foregroundStyle(theme.text)
                        .lineLimit(1)
                        .truncationMode(.tail)
                    if let id = model?.id {
                        CopyIconButton(value: id)
                    }
                }
                if let m = model {
                    Text("\(m.id) · \(m.estimatedSizeFormatted ?? formatBytes(m.estimatedSize))")
                        .font(.brMono(11))
                        .foregroundStyle(theme.textSecondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
            }
            .layoutPriority(1)
            Spacer()
        }
        .padding(.horizontal, 14)
        .padding(.bottom, 10)
    }
}

// MARK: - Section picker

private struct SectionPicker: View {
    @Binding var selection: ModelSettingsScreenVM.Section

    var body: some View {
        HStack {
            Segmented(
                selection: $selection,
                options: ModelSettingsScreenVM.Section.allCases.map {
                    ($0, $0.label)
                }
            )
            Spacer()
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 6)
    }
}

// MARK: - Editor banner

/// The editor banner plus its inline Save-as field. Shared by both tabs so
/// the user can save from wherever the edit was made.
private struct EditorBanner: View {
    var vm: ModelSettingsScreenVM
    let client: BRClient
    let isSlim: Bool

    @State private var saveAsName: String = ""
    @State private var saveAsOpen: Bool = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ProfileEditorBanner(
                state: vm.editorState,
                isSlim: isSlim,
                exposed: loadedProfile?.exposeAsModel ?? false,
                exposedModelId: loadedProfile.map { vm.exposedModelID(forProfile: $0.name) },
                onUpdateBasedOn: {
                    if case .unsaved(let basedOn) = vm.editorState, let basedOn {
                        Task { await vm.updateProfileWithWorking(name: basedOn, client: client) }
                    }
                },
                onSaveAsNew: {
                    saveAsName = vm.suggestSaveAsName()
                    saveAsOpen = true
                },
                onDiscard: {
                    saveAsOpen = false
                    vm.discardWorking()
                }
            )
            if saveAsOpen && vm.profileDirty {
                SaveAsPopover(
                    name: $saveAsName,
                    modelID: vm.modelID,
                    onCommit: {
                        Task {
                            // Stay open on failure so the name can be fixed;
                            // the reason shows in the footer.
                            if await vm.saveWorkingAsNew(name: saveAsName, client: client) {
                                saveAsOpen = false
                            }
                        }
                    },
                    onCancel: { saveAsOpen = false }
                )
            }
        }
    }

    private var loadedProfile: ProfileDTO? {
        if case .loaded(let name) = vm.editorState { return vm.profile(named: name) }
        return nil
    }
}

// MARK: - Profiles tab

private struct ProfilesTab: View {
    var vm: ModelSettingsScreenVM
    /// Bundled presets. Empty when the app was built without the bundled
    /// server package; the group is then left out.
    let presets: [PresetEntry]
    let client: BRClient

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            EditorBanner(vm: vm, client: client, isSlim: false)

            ProfileGroup(
                scope: .model,
                label: String(localized: "settings.profiles.model.label",
                              defaultValue: "Model Profiles · \(vm.model?.id ?? vm.modelID)",
                              comment: "Section label for the per-model profile chip group; placeholder is the model id"),
                names: vm.profiles.map(\.name),
                loadedName: loadedName,
                basedOnName: basedOnName,
                previewName: vm.preview?.scope == .model ? vm.preview?.name : nil,
                onSelect: { vm.selectProfile(name: $0) },
                onRename: { original, renamed in
                    Task { await vm.renameModelProfile(from: original, to: renamed, client: client) }
                }
            )

            if !presets.isEmpty {
                ProfileGroup(
                    scope: .preset,
                    label: String(localized: "settings.profiles.preset.label",
                                  defaultValue: "Preset Profiles",
                                  comment: "Section label above the bundled preset profiles chip group"),
                    names: presets.map(\.name),
                    loadedName: nil,
                    basedOnName: nil,
                    previewName: vm.preview?.scope == .preset ? vm.preview?.name : nil,
                    onSelect: { vm.selectPreset(name: $0) }
                )
            }

            detailCard
        }
    }

    private var loadedName: String? {
        if case .loaded(let name) = vm.editorState { return name }
        return nil
    }

    private var basedOnName: String? {
        if case .unsaved(let basedOn) = vm.editorState { return basedOn }
        return nil
    }

    @ViewBuilder
    private var detailCard: some View {
        if let ref = vm.preview {
            switch ref.scope {
            case .model:
                if let profile = vm.profile(named: ref.name) {
                    modelCard(profile)
                }
            case .preset:
                if let entry = presets.first(where: { $0.name == ref.name }) {
                    presetCard(entry)
                }
            }
        }
    }

    private func modelCard(_ profile: ProfileDTO) -> some View {
        let name = profile.name
        return ProfileDetailCard(
            name: name,
            scope: .model,
            settings: profile.settings ?? [:],
            isLoaded: loadedName == name,
            hasWorking: vm.profileDirty,
            onUpdateFromWorking: {
                Task { await vm.updateProfileWithWorking(name: name, client: client) }
            },
            onDelete: {
                Task { await vm.deleteProfile(name: name, client: client) }
            },
            onClosePreview: { vm.preview = nil },
            exposeAsModel: profile.exposeAsModel ?? false,
            exposedModelId: vm.exposedModelID(forProfile: name),
            onToggleExpose: { exposed in
                Task { await vm.setExposeAsModel(name: name, exposed: exposed, client: client) }
            }
        )
    }

    private func presetCard(_ entry: PresetEntry) -> some View {
        ProfileDetailCard(
            name: entry.displayName,
            scope: .preset,
            subtitle: presetSubtitle(entry),
            settings: entry.settings,
            isLoaded: false,
            hasWorking: vm.profileDirty,
            onUse: { vm.usePreset(entry) },
            onClosePreview: { vm.preview = nil }
        )
    }

    /// A preset carries more keys than a profile can apply; say which ones
    /// are copied so the card does not promise the rest.
    private func presetSubtitle(_ entry: PresetEntry) -> String {
        let copied = String(localized: "settings.profiles.preset.copied_note",
                            defaultValue: "Copies Temperature, Top P, Top K and Max Tokens into the Basic tab; save them as a profile to use them.",
                            comment: "Note on a preset's detail card listing which of its values are used")
        guard let description = entry.description, !description.isEmpty else { return copied }
        return "\(description)\n\(copied)"
    }
}

// MARK: - Basic tab

private struct BasicTab: View {
    @Bindable var vm: ModelSettingsScreenVM
    let client: BRClient

    var body: some View {
        EditorBanner(vm: vm, client: client, isSlim: true)
        SectionHeader(String(localized: "settings.basic.section",
                             defaultValue: "Basic Settings",
                             comment: "Section header above the Basic tab fields"),
                      subtitle: String(localized: "settings.basic.section.subtitle",
                                       defaultValue: "Applied only through a saved profile that is exposed as a model, and only where a request leaves the value unset.",
                                       comment: "Subtitle above the Basic tab fields explaining when the values take effect"))

        // Edits mark the editor unsaved; nothing is sent until the banner's
        // "Save as new" or "Update".
        ListGroup {
            Row(label: String(localized: "settings.basic.max_tokens.label",
                              defaultValue: "Max Tokens",
                              comment: "Row label for the max generated tokens field"),
                sublabel: String(localized: "settings.basic.max_tokens.sub",
                                 defaultValue: "Cap on generated tokens (empty = default)",
                                 comment: "Sublabel for the max generated tokens field")) {
                TextInput(text: vm.bindProfile($vm.maxTokens),
                          placeholder: String(localized: "settings.basic.max_tokens.placeholder",
                                              defaultValue: "Default",
                                              comment: "Placeholder shown when Max Tokens is empty (server default applies)"),
                          mono: true, width: .controlCompact)
            }
            Row(label: String(localized: "settings.basic.temperature.label",
                              defaultValue: "Temperature",
                              comment: "Row label for the sampling temperature field"),
                sublabel: String(localized: "settings.basic.temperature.sub",
                                 defaultValue: "Sampling randomness (≥ 0). 0 = deterministic.",
                                 comment: "Sublabel describing the temperature field range")) {
                TextInput(text: vm.bindProfile($vm.temperature), placeholder: "0.7", mono: true, width: .controlNarrow)
            }
            Row(label: String(localized: "settings.basic.top_p.label",
                              defaultValue: "Top P",
                              comment: "Row label for the top-p nucleus sampling field"),
                sublabel: String(localized: "settings.basic.top_p.sub",
                                 defaultValue: "Nucleus sampling cutoff (0 < p ≤ 1).",
                                 comment: "Sublabel describing the top-p valid range")) {
                TextInput(text: vm.bindProfile($vm.topP), mono: true, width: .controlNarrow)
            }
            Row(label: String(localized: "settings.basic.top_k.label",
                              defaultValue: "Top K",
                              comment: "Row label for the top-k sampling field"),
                sublabel: String(localized: "settings.basic.top_k.sub",
                                 defaultValue: "Limit candidates to top K (positive integer).",
                                 comment: "Sublabel describing the top-k field"),
                isLast: true) {
                TextInput(text: vm.bindProfile($vm.topK), mono: true, width: .controlNarrow)
            }
        }
    }
}
