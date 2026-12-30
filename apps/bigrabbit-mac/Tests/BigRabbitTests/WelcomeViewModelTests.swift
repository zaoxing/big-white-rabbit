// WelcomeViewModel drives the first-run wizard. The interesting behaviors
// are validation gates (storage + api-key) feeding `lastError`, the
// intro → setup → complete state, and the Start Server validation path.

import XCTest
@testable import BigRabbit

@MainActor
final class WelcomeViewModelTests: XCTestCase {

    // AppServices uses a weak reference to its services on WelcomeViewModel,
    // so the test must keep a strong reference for the lifetime of each case.
    private var services: AppServices!

    private func makeVM(basePath: String = "/Users/Fido/.bigrabbit",
                        modelDir: String  = "/Users/Fido/.bigrabbit/models",
                        port: Int = 1919) -> WelcomeViewModel {
        let cfg = AppConfig(
            bindAddress: "127.0.0.1",
            port: port,
            apiKey: nil,
            basePath: basePath,
            modelDir: modelDir,
            hfEndpoint: ""
        )
        services = AppServices(config: cfg, server: nil)
        return WelcomeViewModel(services: services, server: nil)
    }

    // MARK: - flow

    func testStartsOnIntroStep() {
        let vm = makeVM()
        XCTAssertEqual(vm.step, .intro)
    }

    func testBeginSetupAdvancesToSetupAndClearsError() {
        let vm = makeVM()
        vm.portText = "not a port"
        XCTAssertFalse(vm.validateSetup())
        XCTAssertNotNil(vm.lastError)
        vm.beginSetup()
        XCTAssertEqual(vm.step, .setup)
        XCTAssertNil(vm.lastError)
    }

    func testDefaultPortIs1919() {
        let vm = makeVM()
        XCTAssertEqual(vm.portText, "1919")
    }

    // MARK: - validateSetup

    func testValidateSetupHappyPath() {
        let vm = makeVM()
        XCTAssertTrue(vm.validateSetup())
        XCTAssertNil(vm.lastError)
    }

    func testValidateSetupFailsOnEmptyBase() {
        let vm = makeVM()
        vm.basePath = "   "
        XCTAssertFalse(vm.validateSetup())
        XCTAssertEqual(vm.lastError, "Base directory is required.")
    }

    func testValidateSetupFailsOnInvalidPort() {
        let vm = makeVM()
        vm.portText = "0"
        XCTAssertFalse(vm.validateSetup())
        XCTAssertEqual(vm.lastError, "Port must be a number between 1 and 65535.")
    }

    func testValidateSetupFailsOnPortNonNumeric() {
        let vm = makeVM()
        vm.portText = "abc"
        XCTAssertFalse(vm.validateSetup())
        XCTAssertEqual(vm.lastError, "Port must be a number between 1 and 65535.")
    }
}
