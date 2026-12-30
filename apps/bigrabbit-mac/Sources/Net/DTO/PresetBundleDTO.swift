// Shipped preset bundle — the source for the "preset" chips in the per-model
// settings UI. Decoded from the br_preset.json staged inside the app (see
// PresetBundleStore).

import Foundation

struct PresetBundleDTO: Codable, Sendable, Equatable {
    let version: Int
    let presets: [PresetEntry]
}

struct PresetEntry: Codable, Sendable, Equatable, Identifiable {
    let name: String
    let displayName: String
    let description: String?
    /// Sampling/profile settings to apply when this preset is selected.
    /// Free-form key-value to mirror `ProfileTemplate.settings` — see the
    /// ProfileDTO/AnyCodable bridge used by ModelSettingsScreen's apply path.
    let settings: [String: AnyCodable]

    var id: String { name }

    enum CodingKeys: String, CodingKey {
        case name
        case displayName = "display_name"
        case description
        case settings
    }
}
