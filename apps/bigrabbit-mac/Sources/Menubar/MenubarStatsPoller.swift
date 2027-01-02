// Menubar poller: reads the server's root-level /api/status for liveness and
// for the serving counters (requests, tokens, cache ratio, average speeds)
// the Serving Stats submenu and the AVG item show. The counters run from
// server start and need no key. Emits NotificationCenter posts so the menubar
// refreshes without polling state itself.

import Foundation

@MainActor
final class MenubarStatsPoller {
    static let didUpdateNotification = Notification.Name("BRMenubarStatsDidUpdate")

    /// The slice of GET /api/status the menubar shows. Keys mirror the
    /// server JSON; every field is optional so a server that keeps no
    /// counters still decodes (and reads as unknown, "—").
    struct Stats: Codable, Sendable, Equatable {
        var totalPromptTokens: Int?
        var totalCachedTokens: Int?
        /// Cached share of prompt tokens as a 0–1 ratio, not a percentage.
        var cacheEfficiency: Double?
        var avgPrefillTps: Double?
        var avgGenerationTps: Double?
        var totalRequests: Int?

        enum CodingKeys: String, CodingKey {
            case totalPromptTokens = "total_prompt_tokens"
            case totalCachedTokens = "total_cached_tokens"
            case cacheEfficiency  = "cache_efficiency"
            case avgPrefillTps    = "avg_prefill_tps"
            case avgGenerationTps = "avg_generation_tps"
            case totalRequests    = "total_requests"
        }
    }

    private let baseURL: URL
    private let idleInterval: TimeInterval
    private let session: URLSession
    /// Asked on every poll: the key can change while the poller lives.
    private let apiKey: @Sendable () -> String?
    private var task: Task<Void, Never>?
    private(set) var enabledMetrics = EnabledMetrics(average: false)
    private(set) var lastTickWasSuccess = false

    /// Counters since the server started.
    private(set) var sessionStats: Stats?
    private(set) var lastStatusSuccessAt: Date?

    init(
        baseURL: URL,
        interval: TimeInterval = 2.0,
        sessionConfiguration: URLSessionConfiguration? = nil,
        apiKey: @escaping @Sendable () -> String? = { nil }
    ) {
        self.apiKey = apiKey
        self.baseURL = baseURL
        self.idleInterval = interval

        let cfg = sessionConfiguration ?? URLSessionConfiguration.default
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
        cfg.timeoutIntervalForRequest = 5.0
        self.session = URLSession(configuration: cfg)
    }

    func start() {
        stop()
        task = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                await self.refreshOnce()
                try? await Task.sleep(for: .seconds(self.currentPollingInterval))
            }
        }
    }

    func stop() {
        task?.cancel()
        task = nil
    }

    func setEnabledMetrics(_ metrics: EnabledMetrics) {
        enabledMetrics = metrics
    }

    /// Any enabled menubar metric item polls at the user-configured refresh
    /// interval (read live from UserDefaults so setting changes apply on the
    /// next loop pass); otherwise the idle 2 s cadence keeps the Serving
    /// Stats submenu fresh at minimal cost.
    var currentPollingInterval: TimeInterval {
        enabledMetrics.any ? MenubarMetricPrefs.refreshInterval : idleInterval
    }

    deinit {
        // Detached cancel — actor-isolated stop() can't run from deinit.
        task?.cancel()
    }

    // MARK: - Polling

    func refreshOnce() async {
        do {
            let s = try await fetchPublicStatus()
            self.sessionStats = s
            self.lastStatusSuccessAt = Date()
            lastTickWasSuccess = true
            NotificationCenter.default.post(
                name: Self.didUpdateNotification, object: self
            )
        } catch {
            // Suppress: the server may be starting or stopping. The next
            // tick retries.
            let wasSuccess = lastTickWasSuccess
            lastTickWasSuccess = false
            if wasSuccess {
                // Exactly one "server went away" repaint for the menubar
                // metric items, instead of silence or per-tick spam.
                NotificationCenter.default.post(
                    name: Self.didUpdateNotification, object: self
                )
            }
        }
    }

    private func fetchPublicStatus() async throws -> Stats {
        let url = try makeURL(path: "/api/status")
        var req = URLRequest(url: url)
        req.setValue("application/json", forHTTPHeaderField: "Accept")
        if let key = apiKey(), !key.isEmpty {
            req.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        }
        let (data, response) = try await session.data(for: req)
        try validateOK(response)
        return try JSONDecoder().decode(Stats.self, from: data)
    }

    private func makeURL(path: String) throws -> URL {
        var comps = URLComponents(url: baseURL, resolvingAgainstBaseURL: false)
        comps?.path = path.hasPrefix("/") ? path : "/" + path
        guard let url = comps?.url else {
            throw URLError(.badURL)
        }
        return url
    }

    private func validateOK(_ response: URLResponse) throws {
        guard let http = response as? HTTPURLResponse else {
            throw URLError(.badServerResponse)
        }
        guard (200..<300).contains(http.statusCode) else {
            throw URLError(.badServerResponse)
        }
    }
}
