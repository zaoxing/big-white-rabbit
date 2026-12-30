// The slice of GET /admin/api/global-settings the app reads, and the patch
// body it sends back.
//
// The server reports its log level here and applies a new one from a patch;
// everything else about how it runs (host, port, model directory, startup
// model) is launch configuration, which the app keeps in settings.json and
// applies by restarting the server process (see AppConfig, ServerProcess).
//
// The patch shape is FLAT (the request body), not nested.

import Foundation

struct GlobalSettingsDTO: Codable, Equatable, Sendable {
    let server: ServerSettings
    let huggingface: HuggingFaceDTO?
    let modelscope: ModelScopeDTO?

    struct ServerSettings: Codable, Equatable, Sendable {
        /// The running server's effective level, lowercase ("info").
        let logLevel: String
    }

    /// Empty string means "use the default" (huggingface.co).
    struct HuggingFaceDTO: Codable, Equatable, Sendable {
        let endpoint: String
    }

    /// Empty string means "use the default" (modelscope.cn).
    struct ModelScopeDTO: Codable, Equatable, Sendable {
        let endpoint: String
    }
}

/// Patch body for POST /admin/api/global-settings. Fields are flat (not
/// nested); nil fields are omitted from the request.
struct GlobalSettingsPatch: Encodable, Equatable, Sendable {
    /// Launch configuration: recorded by the server but only in effect
    /// after a restart on the port saved in settings.json.
    var port: Int? = nil
    /// A Python logging level name: debug, info, warning, error, critical.
    /// Applied to the running server at once; the server rejects any other
    /// value with a 400.
    var logLevel: String? = nil

    /// Hugging Face mirror endpoint. Empty string = use huggingface.co.
    var hfEndpoint: String? = nil

    /// ModelScope mirror endpoint. Empty string = use modelscope.cn.
    /// Patched via `ms_endpoint` (encoder converts to snake_case).
    var msEndpoint: String? = nil
}

struct UpdateGlobalSettingsResponse: Decodable, Sendable {
    let success: Bool
    let message: String?
    let runtimeApplied: [String]?
}
