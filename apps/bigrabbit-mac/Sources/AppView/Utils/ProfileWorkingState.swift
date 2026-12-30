// The editor state the model settings screen renders against, plus the
// settings keys it reads and writes inside a profile.
//
// Edits are client-only until saved: typing in a field marks the editor
// unsaved, and the server sees nothing until the user chooses "Save as new"
// or "Update". There is no "active profile" on the server to track; a
// profile takes effect only for requests that name its exposed model id.

import Foundation

/// A chip in the Profiles tab: a per-model profile or a bundled preset.
struct ProfileRef: Equatable, Hashable {
    let scope: ProfileScope
    let name: String
}

/// What the banner above the editor shows.
enum ProfileEditorState: Equatable {
    /// A saved profile's values are in the fields, unchanged.
    case loaded(name: String)

    /// The fields differ from what was loaded. `basedOn` is the profile
    /// they were loaded from, nil when typed from scratch or from a preset.
    case unsaved(basedOn: String?)

    /// Nothing loaded and nothing typed.
    case empty
}

/// The profile settings an exposed profile applies to a request. The server
/// stores any key, but overlays only its request-schema sampling fields; of
/// those, these four are the ones this screen edits. Snake case is the wire
/// shape.
enum ProfileSettingsKey {
    static let maxTokens = "max_tokens"
    static let temperature = "temperature"
    static let topP = "top_p"
    static let topK = "top_k"
}
