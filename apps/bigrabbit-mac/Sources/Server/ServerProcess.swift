// Lifecycle owner for the `br serve` child process.
//
// State machine
//   stopped ─start()→ starting ─/health 200→ running ─/health fail×3→ unresponsive
//                       │                       │ ↑                       │
//                       │                       │ └─/health or status OK──┘
//                       │                       │
//                       │                       └─process exit → auto-restart
//                       └─process exit during startup → auto-restart
//
//   stop()  : * → stopping → SIGTERM → wait ≤10s → SIGKILL → stopped
//   forceRestart() : * → SIGKILL → start()
//   crashes : auto-restart with 5s/10s/20s backoff, max 3 attempts, counter
//             resets after 60s of stable .running
//
// Spawn invocation:
//   <python> -m bigrabbit.cli serve --model-dir <dir> --host <addr> --port <port>
//   stdout+stderr → ~/Library/Application Support/BigRabbit/logs/server.log
//   PATH = parent + Homebrew prefixes
//
// Dev override: BR_DEV_SERVER_SCRIPT spawns <python> <script> --port …
// instead, used by Scripts/dev_server.py to exercise the spawn path without
// the full br stack.
//
// State changes posted via NotificationCenter so MenubarController and (in
// PR 6) the AppView shell can react without owning the lifecycle.

import Foundation
import Darwin

struct AutoRestartBudget {
    let maxAttempts: Int
    let stableThreshold: TimeInterval

    private(set) var attempts = 0
    private(set) var healthySince: Date?

    mutating func recordHealthy(at date: Date) {
        if healthySince == nil {
            healthySince = date
        }
        if attempts > 0,
           let since = healthySince,
           date.timeIntervalSince(since) >= stableThreshold {
            attempts = 0
            healthySince = date
        }
    }

    mutating func consumeRestart(at date: Date) -> Int? {
        if let since = healthySince,
           date.timeIntervalSince(since) >= stableThreshold {
            attempts = 0
        }
        healthySince = nil

        guard attempts < maxAttempts else { return nil }
        attempts += 1
        return attempts
    }

    mutating func reset() {
        attempts = 0
        healthySince = nil
    }
}

// @unchecked Sendable: state mutations either happen on the main thread
// (start, stop, force restart, callbacks dispatched via main) or inside
// the @MainActor health-check Task. Process termination handler bounces
// to main before touching state.
final class ServerProcess: @unchecked Sendable {
    enum State: Equatable, Sendable {
        case stopped
        case starting
        case running(pid: Int32)
        case stopping
        case unresponsive(pid: Int32)
        case failed(message: String)

        var isRunningLike: Bool {
            switch self {
            case .running, .unresponsive: return true
            default:                      return false
            }
        }
    }

    enum StartResult: Sendable {
        case started
        case alreadyRunning
        case portConflict(PortConflict)
    }

    enum StartError: Error, LocalizedError, CustomStringConvertible {
        case spawnFailed(String)
        case invalidPort

        var description: String {
            switch self {
            case .spawnFailed(let m): return "Spawn failed: \(m)"
            case .invalidPort: return "Port must be a number between 1 and 65535."
            }
        }

        var errorDescription: String? { description }
    }

    static let stateDidChangeNotification = Notification.Name("BRServerProcessStateDidChange")
    static let portConflictNotification   = Notification.Name("BRServerPortConflict")

    // Inputs

    private(set) var bindAddress: String
    /// The connectable host — normalises `0.0.0.0` → `127.0.0.1` because
    /// `0.0.0.0` is a bind wildcard, not a connectable address.
    var host: String {
        AppConfig.connectableHost(for: bindAddress)
    }
    private(set) var port: Int
    private(set) var basePath: URL
    /// Model root handed to `br serve --model-dir`. `br serve` refuses to
    /// start without a model source, and the app is a pool UI, so this is
    /// always passed. Resolved from the user's saved settings at `start()`;
    /// falls back to `<basePath>/models`. A missing or empty directory is
    /// fine — br serves zero models and the dashboard shows an empty list,
    /// which is exactly the first-launch state.
    private(set) var modelDir: String
    /// Model to warm during server startup, or nil to load lazily. Read from
    /// settings.json at `start()` like host/port/modelDir, so it is whatever
    /// the user last selected rather than whatever this object was built with.
    private(set) var preloadModel: String?
    /// `--safety on`: read from settings.json at `start()`, like the rest.
    private(set) var safetyEnabled: Bool = false
    /// The key the server asks clients for, or nil for none. Read at `start()`; handed
    /// to the child as BR_API_KEY, not as an argument, which `ps` would show.
    private(set) var apiKey: String?
    private let runtime: PythonRuntime
    private var resolver: PortConflictResolver

    /// Apply a new host/port/basePath. Only legal while the server is
    /// stopped — won't take effect until the next `start()`. Caller is
    /// responsible for stopping first; we throw if asked to mutate a live
    /// process so a stale resolver / spawn args can never reach a running
    /// uvicorn.
    enum ReconfigureError: Error { case serverIsLive }
    func reconfigure(bindAddress: String? = nil, port: Int? = nil, basePath: URL? = nil,
                     modelDir: String? = nil, preloadModel: String?? = nil,
                     safetyEnabled: Bool? = nil) throws {
        switch state {
        case .running, .starting, .stopping, .unresponsive:
            throw ReconfigureError.serverIsLive
        case .stopped, .failed:
            break
        }
        if let bindAddress { self.bindAddress = bindAddress }
        if let port { self.port = port }
        if let basePath { self.basePath = basePath }
        if let modelDir, !modelDir.isEmpty { self.modelDir = modelDir }
        // Double optional: the outer nil means "leave it alone", the inner
        // one means "the user selected no startup model". Collapsing them
        // would make clearing the selection impossible.
        if let preloadModel { self.preloadModel = preloadModel }
        if let safetyEnabled { self.safetyEnabled = safetyEnabled }
        self.resolver = PortConflictResolver(host: self.host, port: self.port)
    }

    /// The child's environment with the key set, or cleared: a BR_API_KEY inherited
    /// from somewhere else must not lock a server the settings say is open.
    static func childEnvironment(_ base: [String: String], apiKey: String?) -> [String: String] {
        var env = base
        if let apiKey, !apiKey.isEmpty {
            env["BR_API_KEY"] = apiKey
        } else {
            env.removeValue(forKey: "BR_API_KEY")
        }
        return env
    }

    // Tunables (mirror server_manager.py)

    private let healthCheckInterval: TimeInterval = 5
    private let maxHealthFailures = 3
    private let auxiliaryHealthFreshness: TimeInterval = 15
    private let stopGraceSeconds: TimeInterval = 10

    // State

    private(set) var state: State = .stopped
    private var process: Process?
    private var logHandle: FileHandle?
    private var healthTask: Task<Void, Never>?
    private var consecutiveFailures = 0
    private var autoRestartBudget = AutoRestartBudget(
        maxAttempts: 3,
        stableThreshold: 60
    )
    private var lastAuxiliaryHealthyAt: Date?
    private var expectingExit       = false   // set by stop()/forceRestart() so terminationHandler doesn't trigger auto-restart
    private let logURL: URL

    init(
        runtime: PythonRuntime,
        bindAddress: String = "127.0.0.1",
        port: Int = 1919,
        basePath: URL = ServerProcess.defaultBasePath()
    ) {
        self.runtime  = runtime
        self.bindAddress = bindAddress
        self.port     = port
        self.basePath = basePath
        self.modelDir = AppConfig.defaultModelDir(forBasePath: basePath.path)
        self.logURL   = ServerProcess.defaultLogURL()
        self.resolver = PortConflictResolver(
            host: AppConfig.connectableHost(for: bindAddress),
            port: port
        )
    }

    // MARK: - Public surface

    var isRunning: Bool {
        if case .running = state { return true }
        if case .unresponsive = state { return true }
        return process?.isRunning == true
    }

    var pid: Int32? { process?.processIdentifier }
    var serverLogURL: URL { logURL }

    /// Start the server. Returns .started on success, .alreadyRunning if
    /// already up, or .portConflict if the port is busy. Throws on invalid
    /// persisted settings or spawn failure.
    @discardableResult
    func start() throws -> StartResult {
        switch state {
        case .running, .starting, .unresponsive:
            return .alreadyRunning
        default:
            break
        }

        // Web settings may have changed since the previous child was launched.
        let saved = try AppConfig.readSettings(basePath: basePath.path)
        let env = ProcessInfo.processInfo.environment
        let nextHost = env["BR_HOST"].flatMap { $0.isEmpty ? nil : $0 }
            ?? saved.bindAddress ?? bindAddress
        let nextPort = env["BR_PORT"].flatMap(Int.init) ?? saved.port ?? port
        guard (1...65535).contains(nextPort) else {
            throw StartError.invalidPort
        }
        // `model_dirs` is the ordered list the dashboard writes; its first
        // entry is the download target and the only one br's pool is told
        // about. `model_dir` is the older single-value key.
        let nextModelDir = saved.modelDirs?.first(where: { !$0.isEmpty })
            ?? saved.modelDir
            ?? AppConfig.defaultModelDir(forBasePath: basePath.path)
        let nextPreload = saved.preloadModel.flatMap { $0.isEmpty ? nil : $0 }
        apiKey = env["BR_API_KEY"].flatMap { $0.isEmpty ? nil : $0 }
            ?? saved.apiKey.flatMap { $0.isEmpty ? nil : $0 }
        try reconfigure(bindAddress: nextHost, port: nextPort, modelDir: nextModelDir,
                        preloadModel: .some(nextPreload),
                        safetyEnabled: saved.safetyEnabled ?? false)

        // Sync probe — fast enough on local connect refused.
        if resolver.isPortInUseSync() {
            let conflict = PortConflict(
                pid: resolver.findOwnerPIDSync(),
                isBR: resolver.isBROnPortSync()
            )
            update(.failed(message: "Port \(port) in use" +
                           (conflict.isBR ? " (BigRabbit server already running)" : "")))
            postPortConflict(conflict)
            return .portConflict(conflict)
        }

        try doStart()
        return .started
    }

    /// Graceful stop: SIGTERM → wait ≤ stopGraceSeconds → SIGKILL.
    func stop(timeout: TimeInterval? = nil) async {
        guard isRunning || state == .starting else { return }

        update(.stopping)
        expectingExit = true
        cancelHealthLoop()

        let timeout = timeout ?? stopGraceSeconds
        if let proc = process, proc.isRunning {
            kill(proc.processIdentifier, SIGTERM)

            let deadline = Date().addingTimeInterval(timeout)
            while proc.isRunning && Date() < deadline {
                try? await Task.sleep(for: .milliseconds(100))
            }
            if proc.isRunning {
                kill(proc.processIdentifier, SIGKILL)
                try? await Task.sleep(for: .seconds(0.5))
            }
        }

        // terminationHandler updates state to .stopped; force in case it
        // didn't fire yet.
        if state != .stopped {
            update(.stopped)
        }
        expectingExit = false
        process = nil
        lastAuxiliaryHealthyAt = nil
        closeLog()
    }

    /// Force-restart: SIGKILL the child without waiting, reset counters,
    /// then start() fresh.
    @discardableResult
    func forceRestart() async throws -> StartResult {
        expectingExit = true
        cancelHealthLoop()
        if let proc = process, proc.isRunning {
            kill(proc.processIdentifier, SIGKILL)
            let deadline = Date().addingTimeInterval(2)
            while proc.isRunning && Date() < deadline {
                try? await Task.sleep(for: .milliseconds(50))
            }
        }
        process = nil
        closeLog()
        autoRestartBudget.reset()
        consecutiveFailures = 0
        lastAuxiliaryHealthyAt = nil
        expectingExit = false
        update(.stopped)
        return try start()
    }

    /// Called by lightweight menubar status polling when the server answers
    /// `/api/status`. Under heavy generation load this keeps the UI from
    /// declaring the managed process unresponsive solely because `/health`
    /// was delayed.
    @MainActor
    func recordAuxiliaryHealthSuccess(at date: Date = Date()) {
        lastAuxiliaryHealthyAt = date
        autoRestartBudget.recordHealthy(at: date)
        consecutiveFailures = 0
        switch state {
        case .starting:
            if let pid = process?.processIdentifier {
                update(.running(pid: pid))
            }
        case .unresponsive(let pid):
            update(.running(pid: pid))
        default:
            break
        }
    }

    /// Synchronous SIGTERM-then-SIGKILL of the child, used by signal
    /// handlers (which can't await). Returns when the kernel reports
    /// the PID as gone or after `timeout` seconds.
    func reapSync(timeout: TimeInterval = 5) {
        guard let proc = process, proc.isRunning else { return }
        let pid = proc.processIdentifier
        kill(pid, SIGTERM)
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if kill(pid, 0) != 0 { return }     // process gone
            usleep(100_000)                     // 100 ms
        }
        kill(pid, SIGKILL)
    }

    // MARK: - Internal — spawn

    private func doStart() throws {
        try ensureDir(basePath)
        try ensureDir(logURL.deletingLastPathComponent())
        consecutiveFailures = 0
        lastAuxiliaryHealthyAt = nil

        if !FileManager.default.fileExists(atPath: logURL.path) {
            FileManager.default.createFile(atPath: logURL.path, contents: nil)
        }
        let handle = try FileHandle(forWritingTo: logURL)
        try handle.seekToEnd()
        logHandle = handle

        let proc = Process()
        proc.executableURL = runtime.executable
        proc.arguments = makeArguments()
        proc.environment = Self.childEnvironment(runtime.makeEnvironment(), apiKey: apiKey)
        proc.standardOutput = handle
        proc.standardError  = handle
        proc.terminationHandler = { [weak self] term in
            DispatchQueue.main.async {
                self?.handleProcessExit(code: term.terminationStatus)
            }
        }

        update(.starting)
        do {
            try proc.run()
        } catch {
            closeLog()
            update(.failed(message: "spawn failed: \(error.localizedDescription)"))
            throw StartError.spawnFailed(error.localizedDescription)
        }
        process = proc
        startHealthCheckLoop()
    }

    private func handleProcessExit(code: Int32) {
        let wasExpectingExit = expectingExit
        expectingExit = false
        process = nil
        closeLog()

        if wasExpectingExit {
            update(.stopped)
            return
        }

        switch state {
        case .starting:
            tryAutoRestart(reason: "Server exited with code \(code) during startup")
        case .running, .unresponsive:
            tryAutoRestart(reason: "Server exited with code \(code)")
        default:
            // Unexpected — log and stop.
            update(.stopped)
        }
    }

    private func tryAutoRestart(reason: String) {
        guard let attempt = autoRestartBudget.consumeRestart(at: Date()) else {
            update(.failed(
                message: "\(reason). Auto-restart failed after " +
                         "\(autoRestartBudget.maxAttempts) attempts."
            ))
            return
        }

        consecutiveFailures = 0
        lastAuxiliaryHealthyAt = nil
        let backoff = TimeInterval(5 * (1 << (attempt - 1)))   // 5, 10, 20s

        NSLog(
            "BigRabbit: auto-restart \(attempt)/\(autoRestartBudget.maxAttempts) " +
            "in \(Int(backoff))s — \(reason)"
        )
        update(.starting)

        Task { @MainActor [weak self] in
            try? await Task.sleep(for: .seconds(backoff))
            guard let self else { return }
            // If the user (or stop) intervened during backoff, abort.
            guard case .starting = self.state else { return }

            do {
                self.update(.stopped)
                try self.start()
            } catch {
                self.update(.failed(message: "Auto-restart failed: \(error)"))
            }
        }
    }

    // MARK: - Internal — health check

    private func startHealthCheckLoop() {
        cancelHealthLoop()
        healthTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                await self.tickHealth()
                try? await Task.sleep(for: .seconds(self.healthCheckInterval))
            }
        }
    }

    private func cancelHealthLoop() {
        healthTask?.cancel()
        healthTask = nil
    }

    @MainActor
    private func tickHealth() async {
        switch state {
        case .starting, .running, .unresponsive:
            break
        default:
            return
        }

        let probe = await resolver.probeHealth()
        let now = Date()
        switch state {
        case .starting:
            if probe.ok || hasRecentAuxiliaryHealth(now: now) {
                let pid = process?.processIdentifier ?? 0
                markHealthy(pid: pid, at: now)
            } else {
                logHealthProbeFailure(probe, failures: consecutiveFailures, suppressed: false)
            }
        case .running(let pid), .unresponsive(let pid):
            if probe.ok {
                markHealthy(pid: pid, at: now)
            } else if hasRecentAuxiliaryHealth(now: now) {
                logHealthProbeFailure(probe, failures: consecutiveFailures, suppressed: true)
                markHealthy(pid: pid, at: now)
            } else {
                consecutiveFailures += 1
                logHealthProbeFailure(probe, failures: consecutiveFailures, suppressed: false)
                if consecutiveFailures >= maxHealthFailures,
                   case .running = state {
                    update(.unresponsive(pid: pid))
                }
            }
        default:
            return
        }
    }

    @MainActor
    private func markHealthy(pid: Int32, at date: Date) {
        consecutiveFailures = 0
        autoRestartBudget.recordHealthy(at: date)
        switch state {
        case .starting, .unresponsive:
            update(.running(pid: pid))
        default:
            break
        }
    }

    private func hasRecentAuxiliaryHealth(now: Date) -> Bool {
        guard let lastAuxiliaryHealthyAt else { return false }
        return now.timeIntervalSince(lastAuxiliaryHealthyAt) <= auxiliaryHealthFreshness
    }

    private func logHealthProbeFailure(
        _ result: HealthProbeResult,
        failures: Int,
        suppressed: Bool
    ) {
        let status = result.statusCode.map(String.init) ?? "none"
        let error = result.errorDescription ?? "none"
        NSLog(
            "BigRabbit: health probe failed url=\(result.url) latency_ms=\(result.latencyMs) status=\(status) error=\(error) failures=\(failures) suppressed_by_recent_status=\(suppressed)"
        )
    }

    // MARK: - Internal — helpers

    // Internal, not private, so ServerProcessArgumentsTests can pin the
    // production argv. The integration smoke tests all take the
    // BR_DEV_SERVER_SCRIPT branch below, so the branch every shipped
    // launch uses had no coverage at all until it was found broken.
    func makeArguments() -> [String] {
        let env = ProcessInfo.processInfo.environment
        if let dev = env["BR_DEV_SERVER_SCRIPT"], !dev.isEmpty {
            return [dev, "--host", bindAddress, "--port", String(port)]
        }
        var args = [
            "-m", "bigrabbit.cli", "serve",
            "--model-dir", modelDir,
            "--host", bindAddress,
            "--port", String(port),
            // Requests that overlap decode together instead of taking turns: on
            // Qwen4-35B-A3B four of them generate 109 tok/s in total against 66,
            // and one alone runs as fast as before.
            "--mlx-batch",
        ]
        // Only when the user picked one. Warming a model moves a 15-19 GiB
        // weight load off the first request, but choosing WHICH model is
        // the user's call -- an earlier version passed "first" here and the
        // server loaded whatever happened to sort first, which is not the
        // configuration anyone selected.
        if let preloadModel, !preloadModel.isEmpty {
            args += ["--preload", preloadModel]
        }
        // Over a model directory `--safety on` reviews the models that have
        // bundled probes and leaves the others unreviewed (GET /v1/safety/status
        // says which), so it never stops the server from starting.
        if safetyEnabled {
            args += ["--safety", "on"]
        }
        return args
    }

    private func update(_ next: State) {
        guard state != next else { return }
        state = next
        // Observers (MenubarController.serverStateChanged, AppServices) are
        // `@MainActor`. We can be called from the cooperative executor pool
        // (via `await stop()` / `await forceRestart()` / `tickHealth`), so a
        // direct synchronous post trips Swift 6's actor-isolation check and
        // crashes the parent — see crash report 2026-05-09. Hop to main.
        let note = Self.stateDidChangeNotification
        if Thread.isMainThread {
            NotificationCenter.default.post(name: note, object: self)
        } else {
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                NotificationCenter.default.post(name: note, object: self)
            }
        }
    }

    private func postPortConflict(_ conflict: PortConflict) {
        let note = Self.portConflictNotification
        if Thread.isMainThread {
            NotificationCenter.default.post(name: note, object: self, userInfo: ["conflict": conflict])
        } else {
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                NotificationCenter.default.post(name: note, object: self, userInfo: ["conflict": conflict])
            }
        }
    }

    private func ensureDir(_ url: URL) throws {
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    }

    private func closeLog() {
        try? logHandle?.close()
        logHandle = nil
    }

    static func defaultBasePath() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".bigrabbit", isDirectory: true)
    }

    static func defaultLogURL() -> URL {
        AppConfig.appSupportURL().appendingPathComponent("logs/server.log")
    }
}

// MARK: - Port conflict payload

struct PortConflict: Sendable, Equatable {
    let pid: pid_t?
    let isBR: Bool
}
