import SwiftUI

/// State behind the per-model settings screen.
///
/// The server has no per-model settings record. What it does have is
/// per-model profiles, and a profile changes inference in exactly one way:
/// when it is exposed as a model and a client requests `<model>:<profile>`,
/// its sampling values fill whatever the request left unset. So this screen
/// edits four sampling fields and saves them as an exposed profile; nothing
/// here writes to the base model.
@MainActor
@Observable
final class ModelSettingsScreenVM {
    enum Section: String, Hashable, CaseIterable, Sendable {
        case profiles, basic

        var label: String {
            switch self {
            case .profiles:
                return String(localized: "settings.section.profiles",
                              defaultValue: "Profiles",
                              comment: "Segmented control label for the Profiles tab")
            case .basic:
                return String(localized: "settings.section.basic",
                              defaultValue: "Basic",
                              comment: "Segmented control label for the Basic tab")
            }
        }
    }

    var section: Section = .profiles

    var model: ModelDTO?
    var modelID: String = ""
    var lastError: String?

    // The four values an exposed profile applies. Empty means "not set":
    // the key is left out and the request or server default decides.
    var maxTokens: String = ""
    var temperature: String = ""
    var topP: String = ""
    var topK: String = ""

    var profiles: [ProfileDTO] = []
    /// Profile whose values are loaded in the editor fields. "Update" writes
    /// back to it. Nil when the fields were typed from scratch or came from
    /// a preset.
    var editingProfileName: String?
    /// Chip whose detail card is showing.
    var preview: ProfileRef?
    /// True once a field differs from what was loaded.
    var profileDirty: Bool = false

    var editorState: ProfileEditorState {
        if profileDirty { return .unsaved(basedOn: editingProfileName) }
        if let name = editingProfileName { return .loaded(name: name) }
        return .empty
    }

    func profile(named name: String) -> ProfileDTO? {
        profiles.first { $0.name == name }
    }

    /// The model id a client has to request for the profile to apply.
    func exposedModelID(forProfile name: String) -> String {
        profile(named: name)?.modelId ?? "\(modelID):\(name)"
    }

    /// Binding for an editor field: a real change marks the editor unsaved.
    /// Nothing is sent until the user saves.
    func bindProfile<T: Equatable>(_ binding: Binding<T>) -> Binding<T> {
        Binding(
            get: { binding.wrappedValue },
            set: { newValue in
                let changed = binding.wrappedValue != newValue
                binding.wrappedValue = newValue
                if changed { self.profileDirty = true }
            }
        )
    }

    // MARK: - Loading

    func load(modelID: String, client: BRClient) async {
        if self.modelID != modelID {
            editingProfileName = nil
            preview = nil
        }
        self.modelID = modelID
        do {
            let models = try await client.listModels().models
            self.model = models.first { $0.id == modelID }
            try await reloadProfiles(client: client)
            resetEditor()
            self.lastError = nil
        } catch {
            self.lastError = error.brDescription
        }
    }

    private func reloadProfiles(client: BRClient) async throws {
        self.profiles = try await client.listModelProfiles(id: modelID).profiles
        if let name = editingProfileName, profile(named: name) == nil {
            editingProfileName = nil
        }
        if let ref = preview, ref.scope == .model, profile(named: ref.name) == nil {
            preview = nil
        }
    }

    /// Put the fields back to the loaded profile's values (or blank).
    private func resetEditor() {
        loadFields(from: editingProfileName.flatMap { profile(named: $0)?.settings } ?? [:])
        profileDirty = false
    }

    private func loadFields(from settings: [String: AnyCodable]) {
        maxTokens = Self.fieldText(settings[ProfileSettingsKey.maxTokens])
        temperature = Self.fieldText(settings[ProfileSettingsKey.temperature])
        topP = Self.fieldText(settings[ProfileSettingsKey.topP])
        topK = Self.fieldText(settings[ProfileSettingsKey.topK])
    }

    private static func fieldText(_ value: AnyCodable?) -> String {
        switch value?.value {
        case let v as Int: return String(v)
        case let v as Double:
            return v.rounded() == v && abs(v) < 1e15 ? String(Int(v)) : String(v)
        default: return ""
        }
    }

    // MARK: - Chip selection

    /// Click on a model-profile chip: show its card, and load its values
    /// into the editor unless that would throw away unsaved edits.
    func selectProfile(name: String) {
        let ref = ProfileRef(scope: .model, name: name)
        if preview == ref {
            preview = nil
            return
        }
        preview = ref
        if !profileDirty, let p = profile(named: name) {
            editingProfileName = name
            loadFields(from: p.settings ?? [:])
        }
    }

    /// Click on a preset chip: show its card only. `usePreset` copies it.
    func selectPreset(name: String) {
        let ref = ProfileRef(scope: .preset, name: name)
        preview = (preview == ref) ? nil : ref
    }

    /// Copy a preset's values into the editor as unsaved work. A preset is
    /// only a starting point: it reaches the server when saved as a profile.
    func usePreset(_ entry: PresetEntry) {
        editingProfileName = nil
        loadFields(from: entry.settings)
        profileDirty = true
        preview = nil
        section = .basic
        lastError = nil
    }

    /// Drop unsaved edits.
    func discardWorking() {
        resetEditor()
        lastError = nil
    }

    // MARK: - Settings assembly

    /// The editor's values laid over `base`. An empty field removes its key,
    /// so clearing a field clears the saved value too; keys this screen does
    /// not edit (a `seed` or `stop` set elsewhere) pass through untouched.
    func workingSettings(
        over base: [String: AnyCodable] = [:]
    ) -> Result<[String: AnyCodable], SamplingValidationError> {
        var out = base

        switch SamplingValidator.maxTokens(maxTokens) {
        case .success(let v): out[ProfileSettingsKey.maxTokens] = v.map { AnyCodable($0) }
        case .failure(let e): return .failure(e)
        }
        switch SamplingValidator.temperature(temperature) {
        case .success(let v): out[ProfileSettingsKey.temperature] = v.map { AnyCodable($0) }
        case .failure(let e): return .failure(e)
        }
        switch SamplingValidator.topP(topP) {
        case .success(let v): out[ProfileSettingsKey.topP] = v.map { AnyCodable($0) }
        case .failure(let e): return .failure(e)
        }
        switch SamplingValidator.topK(topK) {
        case .success(let v): out[ProfileSettingsKey.topK] = v.map { AnyCodable($0) }
        case .failure(let e): return .failure(e)
        }
        return .success(out)
    }

    /// Body for "Save as new". Exposed from the start: an unexposed profile
    /// is stored but never reaches inference.
    func createRequest(name: String, settings: [String: AnyCodable]) -> CreateProfileRequest {
        CreateProfileRequest(
            name: name,
            displayName: name,
            settings: settings,
            exposeAsModel: true
        )
    }

    // MARK: - Profile actions

    /// Save the editor's values as a new exposed profile of this model.
    /// Returns false (with `lastError` set) when nothing was saved.
    @discardableResult
    func saveWorkingAsNew(name: String, client: BRClient) async -> Bool {
        let cleanName = name.trimmingCharacters(in: .whitespaces)
        guard !cleanName.isEmpty else { return false }
        let settings: [String: AnyCodable]
        switch workingSettings() {
        case .success(let s): settings = s
        case .failure(let e): lastError = e.message; return false
        }
        do {
            _ = try await client.createModelProfile(
                id: modelID,
                body: createRequest(name: cleanName, settings: settings)
            )
            try await reloadProfiles(client: client)
            editingProfileName = cleanName
            preview = ProfileRef(scope: .model, name: cleanName)
            resetEditor()
            lastError = nil
            return true
        } catch {
            lastError = error.brDescription
            return false
        }
    }

    /// Overwrite an existing profile's four values with the editor's.
    func updateProfileWithWorking(name: String, client: BRClient) async {
        let settings: [String: AnyCodable]
        switch workingSettings(over: profile(named: name)?.settings ?? [:]) {
        case .success(let s): settings = s
        case .failure(let e): lastError = e.message; return
        }
        do {
            _ = try await client.updateModelProfile(
                id: modelID,
                name: name,
                body: UpdateProfileRequest(settings: settings)
            )
            try await reloadProfiles(client: client)
            editingProfileName = name
            resetEditor()
            lastError = nil
        } catch {
            lastError = error.brDescription
        }
    }

    /// Rename a profile. Its exposed model id changes with it, so the
    /// reload matters: clients have to request the new id.
    func renameModelProfile(from original: String, to renamed: String, client: BRClient) async {
        do {
            _ = try await client.updateModelProfile(
                id: modelID,
                name: original,
                body: UpdateProfileRequest(newName: renamed)
            )
            if editingProfileName == original { editingProfileName = renamed }
            if preview == ProfileRef(scope: .model, name: original) {
                preview = ProfileRef(scope: .model, name: renamed)
            }
            try await reloadProfiles(client: client)
            lastError = nil
        } catch {
            lastError = error.brDescription
        }
    }

    /// Flip `expose_as_model`. The body carries only the flag; the server
    /// leaves absent fields alone.
    func setExposeAsModel(name: String, exposed: Bool, client: BRClient) async {
        do {
            _ = try await client.updateModelProfile(
                id: modelID,
                name: name,
                body: UpdateProfileRequest(exposeAsModel: exposed)
            )
            try await reloadProfiles(client: client)
            lastError = nil
        } catch {
            lastError = error.brDescription
        }
    }

    func deleteProfile(name: String, client: BRClient) async {
        do {
            _ = try await client.deleteModelProfile(id: modelID, name: name)
            try await reloadProfiles(client: client)
            lastError = nil
        } catch {
            lastError = error.brDescription
        }
    }

    /// A free name to offer in the Save-as field.
    func suggestSaveAsName() -> String {
        let base = editingProfileName.map { "\($0)-copy" } ?? "profile-1"
        let taken = Set(profiles.map(\.name))
        if !taken.contains(base) { return base }
        let trimmed = base.replacingOccurrences(
            of: #"-\d+$"#, with: "", options: .regularExpression
        )
        var n = 2
        var candidate = "\(trimmed)-\(n)"
        while taken.contains(candidate) {
            n += 1
            candidate = "\(trimmed)-\(n)"
        }
        return candidate
    }
}

// MARK: - Sampling validators
//
// Empty input is always valid and maps to nil: the key is left out of the
// profile. A non-empty value that fails to parse or falls outside the range
// is rejected before anything is sent, so a slipped keystroke cannot be
// saved.

struct SamplingValidationError: Error, Equatable {
    let message: String
}

enum SamplingValidator {
    static func temperature(_ raw: String) -> Result<Double?, SamplingValidationError> {
        let label = String(localized: "settings.validator.temperature.name",
                           defaultValue: "Temperature",
                           comment: "Field name embedded in validation errors for temperature")
        return parseDouble(raw, label: label) { v in
            v >= 0 ? nil : String(localized: "settings.validator.temperature.range",
                                  defaultValue: "Temperature must be ≥ 0.",
                                  comment: "Validation error when temperature is below the allowed range")
        }
    }

    static func topP(_ raw: String) -> Result<Double?, SamplingValidationError> {
        let label = String(localized: "settings.validator.top_p.name",
                           defaultValue: "Top P",
                           comment: "Field name embedded in validation errors for top-p")
        return parseDouble(raw, label: label) { v in
            (v > 0 && v <= 1) ? nil : String(localized: "settings.validator.top_p.range",
                                             defaultValue: "Top P must be in (0, 1].",
                                             comment: "Validation error when top-p falls outside the allowed range")
        }
    }

    static func topK(_ raw: String) -> Result<Int?, SamplingValidationError> {
        let t = raw.trimmingCharacters(in: .whitespaces)
        if t.isEmpty { return .success(nil) }
        guard let v = Int(t) else {
            return .failure(.init(message: String(localized: "settings.validator.top_k.integer",
                                                  defaultValue: "Top K must be an integer.",
                                                  comment: "Validation error when top-k isn't an integer")))
        }
        guard v >= 1 else {
            return .failure(.init(message: String(localized: "settings.validator.top_k.positive",
                                                  defaultValue: "Top K must be a positive integer.",
                                                  comment: "Validation error when top-k isn't positive")))
        }
        return .success(v)
    }

    /// The server refuses a generation cap below 1.
    static func maxTokens(_ raw: String) -> Result<Int?, SamplingValidationError> {
        let t = raw.trimmingCharacters(in: .whitespaces)
        if t.isEmpty { return .success(nil) }
        guard let v = Int(t), v >= 1 else {
            return .failure(.init(message: String(localized: "settings.validator.max_tokens.positive",
                                                  defaultValue: "Max Tokens must be a positive integer.",
                                                  comment: "Validation error when max tokens isn't a positive integer")))
        }
        return .success(v)
    }

    private static func parseDouble(
        _ raw: String,
        label: String,
        check: (Double) -> String?
    ) -> Result<Double?, SamplingValidationError> {
        let t = raw.trimmingCharacters(in: .whitespaces)
        if t.isEmpty { return .success(nil) }
        guard let v = Double(t), v.isFinite else {
            return .failure(.init(message: String(localized: "settings.validator.must_be_number",
                                                  defaultValue: "\(label) must be a number.",
                                                  comment: "Validation error when a sampling field isn't a number; placeholder is the field name")))
        }
        if let msg = check(v) { return .failure(.init(message: msg)) }
        return .success(v)
    }
}
