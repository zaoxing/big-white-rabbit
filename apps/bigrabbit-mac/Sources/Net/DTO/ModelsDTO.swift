// GET /admin/api/models response.
//
// The server exposes no per-model settings, favourites or pinning, so
// `ModelDTO` carries none.

import Foundation

struct ListModelsResponse: Codable, Sendable {
    let models: [ModelDTO]
}

struct ModelDTO: Codable, Equatable, Sendable, Identifiable {
    let id: String
    let displayName: String?
    let modelPath: String?
    let loaded: Bool
    let isLoading: Bool
    let estimatedSize: Int64
    let estimatedSizeFormatted: String?
    let actualSize: Int64?
    let actualSizeFormatted: String?
    let isDefault: Bool?
    let engineType: String?
    let modelType: String?
    /// Lower-level config-derived model class (e.g. `deepseek_v32`,
    /// `glm_moe_dsa`). Used to gate the IndexCache row to DSA models.
    let configModelType: String?
    /// Native context window from the model's config.json. The Context
    /// Bench target selector hides presets beyond it.
    let modelContextLength: Int?
    /// Server-side default for `enable_thinking` derived from the model
    /// (chat template, config). UI shows it as the inherited value when
    /// `enable_thinking` is unset and offers a one-click reset to it.
    let thinkingDefault: Bool?
    /// True when the model is structurally compatible with DFlash (block
    /// diffusion speculative decoding). The toggle stays disabled when false.
    let dflashCompatible: Bool?
    /// Human-readable explanation when `dflashCompatible` is false. Surfaced
    /// as a tooltip on the disabled DFlash toggle.
    let dflashCompatibilityReason: String?
    /// True when the global paged-SSD cache directory is configured. The
    /// DFlash SSD-cache sub-toggle stays disabled when false.
    let dflashSsdCacheAvailable: Bool?
    /// True when the model is structurally compatible with native MTP.
    let mtpCompatible: Bool?
    let mtpCompatibilityReason: String?
    /// Qwen4-Exp PLE mmap capability and server-side forced residency decision.
    let qwen4PleSsdOffloadSupported: Bool?
    let qwen4PleSsdOffloadForced: Bool?
    let qwen4PleResidentBytes: Int64?
    let qwen4PleMmapBytes: Int64?
    /// True for builtin virtual entries (e.g. the MarkItDown document
    /// converter) that have no real load/unload lifecycle.
    let virtual: Bool?
}

extension ModelDTO {
    /// Single size figure for compact UI: the observed footprint once the
    /// model has settled, the estimate while loading or before one exists.
    var sizeLabel: String {
        if isLoading {
            return estimatedSizeFormatted ?? ""
        }
        return actualSizeFormatted ?? estimatedSizeFormatted ?? ""
    }
}

/// Generic acknowledgment shape returned by non-streaming admin endpoints
/// that just need to signal completion (model load/unload, settings patch,
/// task cancel/remove, stats clear, sub-key CRUD, etc.). Server responses
/// vary in which subset of `status`/`message`/`success` they populate, so
/// all three are optional and callers typically only check that the call
/// did not throw.
struct SimpleStatusResponse: Codable, Sendable {
    let status: String?
    let message: String?
    let success: Bool?
}
