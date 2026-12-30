// Benchmark DTOs (throughput + context).
//
// Throughput mirrors the server's /admin/api/bench/* routes (start, results,
// cancel); the context bench mirrors /admin/api/bench/context/*. The Swift
// screens poll the `results` endpoints, which carry the same state the
// server's event streams emit.

import Foundation

// =============================================================================
// MARK: - Device info
// =============================================================================

/// Response from `GET /admin/api/device-info`. Surfaced as a small chip
/// at the top of the Throughput screen so the user can sanity-check
/// which hardware they're benchmarking.
struct DeviceInfoDTO: Codable, Sendable {
    let chipName: String?
    let memoryGb: Int?
    let gpuCores: Int?
}

// =============================================================================
// MARK: - Throughput bench
// =============================================================================

/// Body for `POST /admin/api/bench/start`: everything the server reads.
/// Each prompt length runs once as a single request; each batch size runs
/// once, at the longest prompt length.
struct BenchStartRequest: Encodable, Sendable {
    let modelId: String
    let promptLengths: [Int]
    let generationLength: Int
    let batchSizes: [Int]
}

struct BenchStartResponse: Codable, Sendable {
    let benchId: String
    let status: String
    let totalTests: Int
}

/// Single + batch results share one envelope; `testType` is the
/// discriminator. We use optional fields so a single struct can decode
/// both variants without resorting to an enum-with-associated-values
/// (which would have to be hand-coded for Codable).
struct BenchResultDTO: Codable, Equatable, Sendable {
    let testType: String

    // Single-only
    let pp: Int?
    let tg: Int?
    let ttftMs: Double?
    let tpotMs: Double?
    let processingTps: Double?
    let genTps: Double?
    let e2eLatencyS: Double?
    let totalThroughput: Double?
    let peakMemoryBytes: Int64?

    // Batch-only
    let batchSize: Int?
    let tgTps: Double?
    let ppTps: Double?
    let avgTtftMs: Double?

    /// Why this test produced no measurements (the model could not be
    /// loaded, for example). A failed test carries only this.
    let error: String?

    /// `error` when it says something, else nil.
    var failure: String? {
        guard let error, !error.isEmpty else { return nil }
        return error
    }
}

struct BenchResultsResponse: Codable, Sendable {
    let benchId: String
    /// "running" | "completed" | "cancelled" | "failed"
    let status: String
    let results: [BenchResultDTO]
    let error: String?
}

struct BenchCancelResponse: Codable, Sendable {
    let status: String
    let benchId: String?
}

// =============================================================================
// MARK: - Context bench
// =============================================================================

/// Body for `POST /admin/api/bench/context/start`. `target_tokens` is
/// server-validated against {16384, 32768, 65536, 131072, 262144, 524288}.
struct ContextBenchStartRequest: Encodable, Sendable {
    let modelId: String
    let targetTokens: Int
}

struct ContextBenchStartResponse: Codable, Sendable {
    let benchId: String
    let status: String
    let targetTokens: Int
}

/// Final measurement emitted by the context bench's `result` event and
/// mirrored on `GET /api/bench/context/{id}/results`.
struct ContextBenchResultDTO: Codable, Equatable, Sendable {
    let modelId: String
    let targetTokens: Int
    let nativeContextLength: Int?
    /// Raw admission boundary (token-exact bisection result).
    let measuredTokens: Int
    /// The prompt size the verification prefill actually completed.
    let verifiedTokens: Int
    let verifiedPromptTokens: Int?
    /// Final 2k-floored value written to `max_context_window`.
    let appliedTokens: Int
    let applied: Bool
    /// "memory" | "target" | "native"
    let cappedBy: String
    let attempts: Int
    /// Prefill tok/s of the successful verify run (0 when unmeasured).
    let prefillTps: Double?
    let durationS: Double
}

/// Poll surface for the Swift screen: status + mirrored progress fields
/// (`phase` / `progress` 0-100 / `message`) + the final result.
struct ContextBenchStatusResponse: Codable, Sendable {
    let benchId: String
    /// "running" | "completed" | "cancelled" | "error"
    let status: String
    let phase: String
    let progress: Double
    let message: String
    let result: ContextBenchResultDTO?
    let error: String?
}
