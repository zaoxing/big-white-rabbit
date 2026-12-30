// Profiles DTO surface.
//
// ModelSettingsScreen works on /admin/api/models/{id}/profiles (per-model
// bundles). The settings dict inside a profile is a free-form bag, kept as
// `[String: AnyCodable]` so keys this app does not edit round-trip unchanged.

import Foundation

struct ProfileListResponse: Codable, Sendable {
    let profiles: [ProfileDTO]
}

/// The two chip groups on the Profiles tab. Purely client-side: presets
/// come from the preset file bundled with the app (read-only starting
/// points), model profiles from `models/{id}/profiles`.
enum ProfileScope: String, Hashable, CaseIterable, Sendable {
    case preset, model
}

struct ProfileDTO: Codable, Equatable, Sendable, Identifiable {
    let name: String
    let displayName: String
    let description: String?
    /// Nullable: built-in global templates ship inside the bundle and have
    /// no per-instance creation moment, so the server sends `null` for both
    /// timestamps. User-created profiles and templates always have stamps.
    let createdAt: String?
    let updatedAt: String?
    let sourceTemplate: String?
    /// True for shipped built-in templates (read-only on the server side —
    /// save/update/delete with a built-in name returns 400). UI should
    /// render the Edit/Delete affordances disabled when this is true.
    let isBuiltin: Bool?
    /// Server-side `expose_as_model` — when true this per-model profile is
    /// also published as an independent model ID on /v1/models, overlaying
    /// its settings on the base model per request. Nil for templates and
    /// for servers that predate the feature.
    let exposeAsModel: Bool?
    /// Derived API model ID (`<base-model>:<profile-name>`) the exposed
    /// profile serves under. The server computes it from the profile name;
    /// sent on per-model profile responses only.
    let modelId: String?
    /// Server-derived: true when the profile overrides engine-construction
    /// fields, which the exposed-model overlay ignores. The server owns the
    /// field classification, so the client never mirrors the list.
    let hasEngineFields: Bool?
    /// Free-form; see `ProfileSettingsKey` for the keys the editor reads.
    let settings: [String: AnyCodable]?

    var id: String { name }
}

struct CreateProfileRequest: Encodable, Sendable {
    let name: String
    let displayName: String
    let description: String?
    let sourceTemplate: String?
    let settings: [String: AnyCodable]?
    let alsoSaveAsTemplate: Bool
    let exposeAsModel: Bool

    enum CodingKeys: String, CodingKey {
        case name, displayName, description
        case sourceTemplate = "source_template"
        case settings
        case alsoSaveAsTemplate = "also_save_as_template"
        case exposeAsModel = "expose_as_model"
    }

    init(
        name: String,
        displayName: String,
        description: String? = nil,
        sourceTemplate: String? = nil,
        settings: [String: AnyCodable]? = nil,
        alsoSaveAsTemplate: Bool = false,
        exposeAsModel: Bool = false
    ) {
        self.name = name
        self.displayName = displayName
        self.description = description
        self.sourceTemplate = sourceTemplate
        self.settings = settings
        self.alsoSaveAsTemplate = alsoSaveAsTemplate
        self.exposeAsModel = exposeAsModel
    }
}

struct CreateProfileResponse: Decodable, Sendable {
    let profile: ProfileDTO
}

/// Body for PUT /admin/api/models/{id}/profiles/{name}. Mirrors the Python
/// `UpdateProfileRequest` — every field is optional so the server merges
/// instead of resetting. The Profiles tab's "Update <name>" action uses
/// just `settings` to push the working profile into an existing slot.
struct UpdateProfileRequest: Encodable, Sendable {
    let newName: String?
    let displayName: String?
    let description: String?
    let settings: [String: AnyCodable]?
    let sourceTemplate: String?
    let alsoSaveAsTemplate: Bool
    /// Nil is omitted from the body — the server treats an absent flag as
    /// "don't touch", so settings-only updates never clobber exposure
    /// state set elsewhere (e.g. the web dashboard).
    let exposeAsModel: Bool?

    enum CodingKeys: String, CodingKey {
        case newName = "new_name"
        case displayName = "display_name"
        case description
        case settings
        case sourceTemplate = "source_template"
        case alsoSaveAsTemplate = "also_save_as_template"
        case exposeAsModel = "expose_as_model"
    }

    init(
        newName: String? = nil,
        displayName: String? = nil,
        description: String? = nil,
        settings: [String: AnyCodable]? = nil,
        sourceTemplate: String? = nil,
        alsoSaveAsTemplate: Bool = false,
        exposeAsModel: Bool? = nil
    ) {
        self.newName = newName
        self.displayName = displayName
        self.description = description
        self.settings = settings
        self.sourceTemplate = sourceTemplate
        self.alsoSaveAsTemplate = alsoSaveAsTemplate
        self.exposeAsModel = exposeAsModel
    }
}

struct UpdateProfileResponse: Decodable, Sendable {
    let profile: ProfileDTO
}

struct DeleteResponse: Decodable, Sendable {
    let deleted: Bool
    let name: String?
}

// MARK: - AnyCodable bridge

/// Loose-typed JSON value used to round-trip the settings dict inside a
/// profile without enumerating every concrete type. Sufficient for PR 8's
/// needs (passing the dict back to the server unchanged).
struct AnyCodable: Codable, Equatable, Sendable {
    let value: any Sendable

    init(_ value: any Sendable) { self.value = value }

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() {
            self.value = NSNull()
        } else if let bool = try? c.decode(Bool.self) {
            self.value = bool
        } else if let int = try? c.decode(Int.self) {
            self.value = int
        } else if let double = try? c.decode(Double.self) {
            self.value = double
        } else if let string = try? c.decode(String.self) {
            self.value = string
        } else if let array = try? c.decode([AnyCodable].self) {
            self.value = array
        } else if let dict = try? c.decode([String: AnyCodable].self) {
            self.value = dict
        } else {
            throw DecodingError.dataCorruptedError(
                in: c, debugDescription: "Unsupported AnyCodable value"
            )
        }
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        switch value {
        case is NSNull:               try c.encodeNil()
        case let v as Bool:            try c.encode(v)
        case let v as Int:             try c.encode(v)
        case let v as Double:          try c.encode(v)
        case let v as String:          try c.encode(v)
        case let v as [AnyCodable]:    try c.encode(v)
        case let v as [String: AnyCodable]: try c.encode(v)
        default:
            throw EncodingError.invalidValue(
                value,
                EncodingError.Context(
                    codingPath: encoder.codingPath,
                    debugDescription: "Unsupported AnyCodable value"
                )
            )
        }
    }

    static func == (lhs: AnyCodable, rhs: AnyCodable) -> Bool {
        switch (lhs.value, rhs.value) {
        case (is NSNull, is NSNull): return true
        case let (l as Bool,   r as Bool):   return l == r
        case let (l as Int,    r as Int):    return l == r
        case let (l as Double, r as Double): return l == r
        case let (l as String, r as String): return l == r
        case let (l as [AnyCodable], r as [AnyCodable]): return l == r
        case let (l as [String: AnyCodable], r as [String: AnyCodable]): return l == r
        default: return false
        }
    }
}
