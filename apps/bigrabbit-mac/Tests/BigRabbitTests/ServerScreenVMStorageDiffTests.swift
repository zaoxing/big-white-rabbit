// ServerScreenVM.storageDiff is what gates the Apply button and the actual
// migration. The risk is false-positive diffs (claiming a change when there
// isn't one) that would bounce the server for an idempotent click — or
// false-negative diffs that silently swallow user edits.
//
// All cases below feed the diff text fields that look textually different
// from `services.config` but are semantically equivalent — and assert no
// diff is reported.
//
// The second half covers what the screen saves while the server is running:
// the launch configuration lives in settings.json and is read from there on
// every start, so a change that is not written does not survive the restart
// that applies it.

import XCTest
@testable import BigRabbit

@MainActor
final class ServerScreenVMStorageDiffTests: XCTestCase {

    private func makeServices(basePath: String, modelDirs: [String]) -> AppServices {
        let cfg = AppConfig(
            bindAddress: "127.0.0.1",
            port: 8080,
            apiKey: nil,
            basePath: basePath,
            modelDir: modelDirs[0],
            modelDirs: modelDirs,
            hfEndpoint: ""
        )
        return AppServices(config: cfg, server: nil)
    }

    private func makeServices(basePath: String, modelDir: String) -> AppServices {
        makeServices(basePath: basePath, modelDirs: [modelDir])
    }

    func testNoChanges() {
        let services = makeServices(basePath: "/Users/Fido/.bigrabbit",
                                    modelDir: "/Users/Fido/.bigrabbit/models")
        let vm = ServerScreenVM()
        vm.basePathText = "/Users/Fido/.bigrabbit"
        vm.modelDirText = "/Users/Fido/.bigrabbit/models"

        let diff = vm.storageDiff(services: services)
        XCTAssertFalse(diff.baseChanged)
        XCTAssertFalse(diff.modelDirChanged)
        XCTAssertFalse(diff.hasChanges)
    }

    func testBaseChangedOnly() {
        let services = makeServices(basePath: "/Users/Fido/.bigrabbit",
                                    modelDir: "/Users/Fido/.bigrabbit/models")
        let vm = ServerScreenVM()
        vm.basePathText = "/Users/Fido/.bigrabbit-other"
        vm.modelDirText = "/Users/Fido/.bigrabbit/models"

        let diff = vm.storageDiff(services: services)
        XCTAssertTrue(diff.baseChanged)
        XCTAssertFalse(diff.modelDirChanged)
        XCTAssertEqual(diff.normalizedBase, "/Users/Fido/.bigrabbit-other")
    }

    func testModelDirChangedOnly() {
        let services = makeServices(basePath: "/Users/Fido/.bigrabbit",
                                    modelDir: "/Users/Fido/.bigrabbit/models")
        let vm = ServerScreenVM()
        vm.basePathText = "/Users/Fido/.bigrabbit"
        vm.modelDirText = "/Volumes/SSD/models"

        let diff = vm.storageDiff(services: services)
        XCTAssertFalse(diff.baseChanged)
        XCTAssertTrue(diff.modelDirChanged)
        XCTAssertEqual(diff.normalizedModelDir, "/Volumes/SSD/models")
    }

    func testBothChanged() {
        let services = makeServices(basePath: "/Users/Fido/.bigrabbit",
                                    modelDir: "/Users/Fido/.bigrabbit/models")
        let vm = ServerScreenVM()
        vm.basePathText = "/Users/Fido/.bigrabbit-other"
        vm.modelDirText = "/Volumes/SSD/models"

        XCTAssertTrue(vm.storageDiff(services: services).hasChanges)
    }

    func testTrailingSlashNormalizesToNoDiff() {
        // standardizingPath strips the trailing slash. Typing it in the
        // field must not flip the Apply button into "pending".
        let services = makeServices(basePath: "/Users/Fido/.bigrabbit",
                                    modelDir: "/Users/Fido/.bigrabbit/models")
        let vm = ServerScreenVM()
        vm.basePathText = "/Users/Fido/.bigrabbit/"
        vm.modelDirText = "/Users/Fido/.bigrabbit/models/"

        let diff = vm.storageDiff(services: services)
        XCTAssertFalse(diff.baseChanged)
        XCTAssertFalse(diff.modelDirChanged)
    }

    func testWhitespaceNormalizesToNoDiff() {
        let services = makeServices(basePath: "/Users/Fido/.bigrabbit",
                                    modelDir: "/Users/Fido/.bigrabbit/models")
        let vm = ServerScreenVM()
        vm.basePathText = "  /Users/Fido/.bigrabbit  "
        vm.modelDirText = "\n/Users/Fido/.bigrabbit/models\t"

        let diff = vm.storageDiff(services: services)
        XCTAssertFalse(diff.baseChanged)
        XCTAssertFalse(diff.modelDirChanged)
    }

    func testTildeExpansion() {
        let home = NSHomeDirectory()
        let services = makeServices(basePath: "\(home)/.bigrabbit",
                                    modelDir: "\(home)/.bigrabbit/models")
        let vm = ServerScreenVM()
        vm.basePathText = "~/.bigrabbit"
        vm.modelDirText = "~/.bigrabbit/models"

        let diff = vm.storageDiff(services: services)
        XCTAssertFalse(diff.baseChanged,
                       "tilde must expand before comparing to the home-absolute config value")
        XCTAssertFalse(diff.modelDirChanged)
    }

    func testClearedFieldsAreReportedForApplyToReject() {
        // Clearing a field is a real edit, but not one that can be applied:
        // the server needs a base path and a model directory. The diff
        // reports both so applyServerSettings can refuse with a message.
        let services = makeServices(basePath: "/Users/Fido/.bigrabbit",
                                    modelDir: "/Users/Fido/.bigrabbit/models")
        let vm = ServerScreenVM()
        vm.basePathText = ""
        vm.modelDirText = ""

        let diff = vm.storageDiff(services: services)
        XCTAssertFalse(diff.baseChanged)
        XCTAssertTrue(diff.baseEmpty)
        XCTAssertTrue(diff.modelDirChanged)
        XCTAssertEqual(diff.normalizedModelDir, "")

        vm.applyServerSettings(services: services)
        XCTAssertNotNil(vm.lastError)
    }

    func testOnlyTheFirstSavedModelDirIsCompared() {
        // settings.json written by an older build can list several model
        // directories, but only the first reaches the server. Showing it
        // unedited must not read as a pending change.
        let services = makeServices(
            basePath: "/Users/Fido/.bigrabbit",
            modelDirs: ["/Users/Fido/.bigrabbit/models", "/Volumes/SSD/models"]
        )
        let vm = ServerScreenVM()
        vm.applyConfig(services.config)

        XCTAssertEqual(vm.modelDirText, "/Users/Fido/.bigrabbit/models")
        XCTAssertFalse(vm.storageDiff(services: services).hasChanges)
        XCTAssertFalse(vm.hasPendingServerChanges(services: services))
    }

    func testPortEditIsPendingUntilItMatchesTheSavedPort() {
        let services = makeServices(basePath: "/Users/Fido/.bigrabbit",
                                    modelDir: "/Users/Fido/.bigrabbit/models")
        let vm = ServerScreenVM()
        vm.applyConfig(services.config)
        XCTAssertFalse(vm.hasPendingServerChanges(services: services))

        vm.portText = "9090"
        XCTAssertTrue(vm.hasPendingServerChanges(services: services))

        vm.portText = " 8080 "
        XCTAssertFalse(vm.hasPendingServerChanges(services: services))
    }

    func testConfigChangeKeepsADraftButRefreshesUntouchedFields() {
        // Any config notification (a server state change republishes it)
        // re-runs applyConfig. A field the user is editing must survive it;
        // one they have not touched follows the config.
        var cfg = makeServices(basePath: "/Users/Fido/.bigrabbit",
                               modelDir: "/Users/Fido/.bigrabbit/models").config
        let vm = ServerScreenVM()
        vm.applyConfig(cfg)

        vm.portText = "9090"
        cfg.setModelDirs(["/Volumes/SSD/models"])
        vm.applyConfig(cfg)

        XCTAssertEqual(vm.portText, "9090")
        XCTAssertEqual(vm.modelDirText, "/Volumes/SSD/models")
    }

    func testApplyConfigKeepsIPv4WildcardButUsesLoopbackEndpoint() {
        let cfg = AppConfig(
            bindAddress: "0.0.0.0",
            port: 8080,
            apiKey: nil,
            basePath: "/Users/Fido/.bigrabbit",
            modelDir: "/Users/Fido/.bigrabbit/models",
            modelDirs: ["/Users/Fido/.bigrabbit/models"],
            hfEndpoint: ""
        )
        let vm = ServerScreenVM()

        vm.applyConfig(cfg)

        XCTAssertEqual(vm.host, "0.0.0.0")
        XCTAssertEqual(vm.appliedBindAddress, "0.0.0.0")
        XCTAssertEqual(vm.effectiveHost, "127.0.0.1")
    }

    func testApplyConfigDualStackWildcardUsesLoopbackEndpoint() {
        let cfg = AppConfig(
            bindAddress: "::",
            port: 8080,
            apiKey: nil,
            basePath: "/Users/Fido/.bigrabbit",
            modelDir: "/Users/Fido/.bigrabbit/models",
            modelDirs: ["/Users/Fido/.bigrabbit/models"],
            hfEndpoint: ""
        )
        let vm = ServerScreenVM()

        vm.applyConfig(cfg)

        XCTAssertEqual(vm.host, "::")
        XCTAssertEqual(vm.appliedBindAddress, "::")
        // :: is a dual-stack wildcard: it accepts IPv4 and IPv6, but the app's
        // own client connects over loopback.
        XCTAssertEqual(vm.effectiveHost, "127.0.0.1")
    }

    func testApplyConfigShowsSavedAutoStart() {
        let cfg = AppConfig(
            bindAddress: "127.0.0.1",
            port: 8080,
            autoStartOnLaunch: false,
            apiKey: nil,
            basePath: "/Users/Fido/.bigrabbit",
            modelDir: "/Users/Fido/.bigrabbit/models",
            modelDirs: ["/Users/Fido/.bigrabbit/models"],
            hfEndpoint: ""
        )
        let vm = ServerScreenVM()

        vm.applyConfig(cfg)

        XCTAssertFalse(vm.autoStartOnLaunch)
    }

    // MARK: - Saved while the server is running

    /// AppServices over a throwaway base path, reporting a running server.
    /// No ServerProcess is attached, so nothing is spawned; what is under
    /// test is what reaches settings.json, which is what a restart reads.
    private func makeRunningServices() throws -> (AppServices, String) {
        let base = FileManager.default.temporaryDirectory
            .appendingPathComponent("br-server-screen-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: base) }
        let services = makeServices(basePath: base.path,
                                    modelDir: base.appendingPathComponent("models").path)
        try services.config.save()
        services.serverState = .running(pid: ProcessInfo.processInfo.processIdentifier)
        return (services, base.path)
    }

    func testPortChangeIsSavedWhileServerIsRunning() async throws {
        // ServerProcess.start() re-reads settings.json. A port held only in
        // memory lost to the saved one on the restart that was meant to
        // apply it.
        let (services, base) = try makeRunningServices()

        try await services.applyServerEndpoint(port: 9191)

        XCTAssertEqual(try AppConfig.readSettingsForTests(basePath: base).port, 9191)
        XCTAssertEqual(services.config.port, 9191)
    }

    func testListenAddressChangeIsSavedWhileServerIsRunning() async throws {
        let (services, base) = try makeRunningServices()

        try await services.applyServerEndpoint(host: "0.0.0.0")

        let saved = try AppConfig.readSettingsForTests(basePath: base)
        XCTAssertEqual(saved.bindAddress, "0.0.0.0")
        XCTAssertEqual(saved.port, 8080, "an unchanged port must survive a host-only save")
        XCTAssertEqual(services.config.bindAddress, "0.0.0.0")
    }

    func testAutoStartIsSavedWhileServerIsRunning() throws {
        // The server neither stores nor reports this flag, so the only copy
        // that survives a relaunch is the one in settings.json.
        let (services, base) = try makeRunningServices()
        let vm = ServerScreenVM()
        vm.applyConfig(services.config)
        XCTAssertTrue(vm.autoStartOnLaunch)

        vm.autoStartOnLaunch = false
        vm.saveAutoStartOnLaunch(services: services)

        XCTAssertEqual(try AppConfig.readSettingsForTests(basePath: base).autoStartOnLaunch, false)
        XCTAssertFalse(services.config.autoStartOnLaunch)
        XCTAssertNil(vm.lastError)
    }
}
