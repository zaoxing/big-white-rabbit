// PR 7 — typed wrappers + URL constants for the /admin/api/* surface used by
// PR 7 screens. Kept separate from `BRClient.swift` so PR 8/9 can grow this
// file without churning the client itself.
//
// The actual `getX()` methods live as extensions on `BRClient` (see
// `BRClient.swift`). This file is the canonical list of paths so future
// fixture-capture scripts (`Scripts/capture_fixtures.sh`) can read them.

import Foundation

enum AdminAPI {
    static let prefix = "/admin/api"

    static let login           = "\(prefix)/login"
    static let globalSettings  = "\(prefix)/global-settings"
    static let serverInfo      = "\(prefix)/server-info"
    static let usage           = "\(prefix)/usage"
    static let stats           = "\(prefix)/stats"
    static let statsClear      = "\(prefix)/stats/clear"
    static let logs            = "\(prefix)/logs"

    static let models          = "\(prefix)/models"
    static func loadModel(_ id: String) -> String   { "\(models)/\(id)/load" }
    static func unloadModel(_ id: String) -> String { "\(models)/\(id)/unload" }
    static let reloadModels    = "\(prefix)/reload"

    static func modelProfiles(_ id: String) -> String { "\(models)/\(id)/profiles" }
    static func modelProfile(_ id: String, _ name: String) -> String {
        "\(models)/\(id)/profiles/\(name)"
    }

    static let hfTasks         = "\(prefix)/hf/tasks"
    static let hfDownload      = "\(prefix)/hf/download"
    static func hfCancel(_ taskId: String) -> String { "\(prefix)/hf/cancel/\(taskId)" }
    static func hfRetry(_ taskId: String) -> String  { "\(prefix)/hf/retry/\(taskId)" }
    static func hfTask(_ taskId: String) -> String   { "\(prefix)/hf/task/\(taskId)" }
    static let hfRecommended   = "\(prefix)/hf/recommended"
    static let hfSearch        = "\(prefix)/hf/search"
    static let hfModelInfo     = "\(prefix)/hf/model-info"
    static func hfModel(_ name: String) -> String { "\(prefix)/hf/models/\(name)" }

    // Phase 2 — ModelScope downloader (mirrors the /hf/* surface 1:1, just
    // pointed at the parallel pipeline backed by ms_downloader.py).
    static let msStatus        = "\(prefix)/ms/status"
    static let msTasks         = "\(prefix)/ms/tasks"
    static let msDownload      = "\(prefix)/ms/download"
    static func msCancel(_ taskId: String) -> String { "\(prefix)/ms/cancel/\(taskId)" }
    static func msRetry(_ taskId: String) -> String  { "\(prefix)/ms/retry/\(taskId)" }
    static func msTask(_ taskId: String) -> String   { "\(prefix)/ms/task/\(taskId)" }
    static let msRecommended   = "\(prefix)/ms/recommended"
    static let msSearch        = "\(prefix)/ms/search"
    static let msModelInfo     = "\(prefix)/ms/model-info"

    // PR 13 — Throughput bench
    static let deviceInfo      = "\(prefix)/device-info"
    static let benchStart      = "\(prefix)/bench/start"
    static func benchResults(_ benchId: String) -> String { "\(prefix)/bench/\(benchId)/results" }
    static func benchCancel(_ benchId: String) -> String  { "\(prefix)/bench/\(benchId)/cancel" }

    // Context bench
    static let contextBenchStart   = "\(prefix)/bench/context/start"
    static func contextBenchResults(_ benchId: String) -> String { "\(prefix)/bench/context/\(benchId)/results" }
    static func contextBenchCancel(_ benchId: String) -> String  { "\(prefix)/bench/context/\(benchId)/cancel" }
}
