// GET /admin/api/stats and /admin/api/usage. Only the slice the app renders
// is decoded: the Status screen's tiles and rows.

import Foundation

struct StatsDTO: Codable, Equatable, Sendable {
    let totalTokensServed: Int
    let totalCachedTokens: Int
    let cacheEfficiency: Double
    let totalPromptTokens: Int
    let totalCompletionTokens: Int
    let totalRequests: Int
    let avgPrefillTps: Double
    let avgGenerationTps: Double
    let uptimeSeconds: Double

    let activeModels: ActiveModelsDTO
    /// Loaded model weights against the pool's budget for them. Absent when
    /// the server runs a single model without a pool.
    let memory: MemoryDTO?

    struct ActiveModelsDTO: Codable, Equatable, Sendable {
        let models: [ActiveModelDTO]
    }

    struct MemoryDTO: Codable, Equatable, Sendable {
        let residentBytes: Int64
        let budgetBytes: Int64
    }

    struct ActiveModelDTO: Codable, Equatable, Sendable, Identifiable {
        let id: String
        let estimatedSizeFormatted: String?
        /// Requests this model is serving right now.
        let inFlight: Int?
    }
}

/// Per-model request and token totals from `GET /admin/api/usage`, counted
/// since the server started. Contains no conversation or client data.
struct UsageHistoryDTO: Decodable {
    let totals: UsageTotalsDTO
    let models: [UsageTotalsDTO]

    struct UsageTotalsDTO: Decodable {
        let modelId: String?
        let requests: Int
        let totalTokens: Int
        let promptTokens: Int
        let completionTokens: Int
        let cachedTokens: Int
        let generationTps: Double?
        let cacheEfficiency: Double
    }
}
