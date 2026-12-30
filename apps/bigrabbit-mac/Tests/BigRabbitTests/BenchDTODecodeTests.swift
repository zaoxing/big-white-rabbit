// The throughput bench's wire contract and the run state built on it.
//
// `ThroughputBenchScreenVM` polls `/results` once a second, so a response
// that fails to decode is not one error but one per second for the length of
// the run. The decode tests pin the shape the server sends today and the
// keys the app must tolerate being absent; the state tests pin when a run
// counts as over, which is what frees the screen to start another.

import XCTest
@testable import BigRabbit

final class BenchDTODecodeTests: XCTestCase {

    /// Mirrors the `BRClient` decoder configuration.
    private let decoder: JSONDecoder = {
        let d = JSONDecoder()
        d.keyDecodingStrategy = .convertFromSnakeCase
        return d
    }()

    /// Same source-relative resolution DTOFixtureTests uses — the fixtures are
    /// git artifacts, not bundle resources.
    private func loadFixture(_ name: String) throws -> Data {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures")
            .appendingPathComponent("\(name).json")
        return try Data(contentsOf: url)
    }

    private func results(status: String, _ rows: String = "[]", error: String = "null") throws -> BenchResultsResponse {
        let json = """
        {"bench_id": "b-1", "status": "\(status)", "results": \(rows), "error": \(error)}
        """
        return try decoder.decode(BenchResultsResponse.self, from: Data(json.utf8))
    }

    // MARK: Request

    func testStartRequestSendsOnlyWhatTheServerReads() throws {
        let request = BenchStartRequest(
            modelId: "model",
            promptLengths: [1024, 4096],
            generationLength: 128,
            batchSizes: [2]
        )
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: encoder.encode(request))
                as? [String: Any]
        )
        XCTAssertEqual(Set(object.keys),
                       ["model_id", "prompt_lengths", "generation_length", "batch_sizes"])
        XCTAssertEqual(object["prompt_lengths"] as? [Int], [1024, 4096])
        XCTAssertEqual(object["generation_length"] as? Int, 128)
    }

    // MARK: Results

    func testDecodeCurrentServerResults() throws {
        let response = try decoder.decode(
            BenchResultsResponse.self, from: try loadFixture("bench-results")
        )
        XCTAssertEqual(response.status, "completed")
        XCTAssertEqual(response.results.count, 3)

        let single = try XCTUnwrap(response.results.first)
        XCTAssertEqual(single.testType, "single")
        XCTAssertEqual(single.ttftMs, 820.4)
        XCTAssertEqual(single.processingTps, 1200.5)
        XCTAssertEqual(single.peakMemoryBytes, 44_236_247_040)
        XCTAssertNil(single.failure)

        let batch = try XCTUnwrap(response.results.first { $0.testType == "batch" })
        XCTAssertEqual(batch.batchSize, 4)
        XCTAssertEqual(batch.tgTps, 180.4)
        XCTAssertEqual(batch.avgTtftMs, 910.0)
    }

    func testFailedTestCarriesItsError() throws {
        // A test the server could not run arrives with every measurement
        // null. Without the error it rendered as a row of dashes.
        let response = try decoder.decode(
            BenchResultsResponse.self, from: try loadFixture("bench-results")
        )
        let failed = try XCTUnwrap(response.results.first { $0.pp == 200_000 && $0.testType == "single" })

        XCTAssertNil(failed.ttftMs)
        XCTAssertEqual(failed.failure,
                       "ValueError: prompt of 200000 tokens exceeds the context window of 4096")
    }

    func testEmptyErrorIsNotAFailure() throws {
        let response = try results(status: "running", """
        [{"test_type": "single", "pp": 1024, "tg": 8, "error": ""}]
        """)
        XCTAssertNil(response.results.first?.failure)
    }

    func testDecodeResultsWithoutPerRowErrorOrAliases() throws {
        // Absent keys must decode as nil, not throw.
        let response = try decoder.decode(
            BenchResultsResponse.self, from: try loadFixture("bench-results-legacy")
        )
        let row = try XCTUnwrap(response.results.first)
        XCTAssertNil(row.error)
        XCTAssertNil(row.tgTps)
        XCTAssertEqual(row.genTps, 62.3)
    }

    func testDeviceInfoDecodesTheServersKeys() throws {
        let json = """
        {"machine": "MacBookPro18,2", "chip": "Apple M1 Max", "chip_name": "Apple M1 Max",
         "memory_gb": 64, "cpu_count": 10, "physical_cpus": 10, "gpu_cores": 24,
         "memory_bytes": 68719476736, "notes": []}
        """
        let device = try decoder.decode(DeviceInfoDTO.self, from: Data(json.utf8))
        XCTAssertEqual(device.chipName, "Apple M1 Max")
        XCTAssertEqual(device.memoryGb, 64)
        XCTAssertEqual(device.gpuCores, 24)
    }

    // MARK: Run state

    func testTerminalStatuses() {
        for status in ["completed", "cancelled", "failed", "Completed"] {
            XCTAssertTrue(ThroughputBenchScreenVM.isTerminal(status: status), status)
        }
        for status in ["running", "cancelling", ""] {
            XCTAssertFalse(ThroughputBenchScreenVM.isTerminal(status: status), status)
        }
    }

    @MainActor
    func testCancelHoldsTheRunUntilTheServerConfirms() throws {
        // The server stops only between tests. Until it has, a new run is
        // refused as "still running", so the screen must not offer one.
        let vm = ThroughputBenchScreenVM()
        vm.selectedModelId = "model"
        XCTAssertTrue(vm.canRun)

        vm.markStarted(benchId: "b-1")
        vm.markCancelling()
        XCTAssertTrue(vm.running)
        XCTAssertTrue(vm.cancelling)
        XCTAssertFalse(vm.canRun)

        // Still mid-test: nothing changes.
        XCTAssertFalse(vm.absorb(try results(status: "running")))
        XCTAssertTrue(vm.cancelling)
        XCTAssertFalse(vm.canRun)

        // Terminal: the screen is free again.
        XCTAssertTrue(vm.absorb(try results(status: "cancelled")))
        XCTAssertFalse(vm.running)
        XCTAssertFalse(vm.cancelling)
        XCTAssertTrue(vm.canRun)
    }

    @MainActor
    func testCompletedRunEndsPollingAndKeepsItsRows() throws {
        let vm = ThroughputBenchScreenVM()
        vm.markStarted(benchId: "3f9c1a2b7d4e")

        let response = try decoder.decode(
            BenchResultsResponse.self, from: try loadFixture("bench-results")
        )
        XCTAssertTrue(vm.absorb(response), "a completed run must stop the poll")

        XCTAssertFalse(vm.running)
        XCTAssertEqual(vm.singleResults.map(\.pp), [1024, 200_000])
        XCTAssertEqual(vm.batchResults.map(\.batchSize), [4])
        // The failed test is named in the export rather than dashed out.
        XCTAssertTrue(vm.exportText.contains("pp 200000 / tg 128\tfailed: ValueError"))
        XCTAssertFalse(vm.exportText.contains("# Context"))
    }

    @MainActor
    func testFailedRunSurfacesTheServersError() throws {
        let vm = ThroughputBenchScreenVM()
        vm.markStarted(benchId: "b-1")

        XCTAssertTrue(vm.absorb(try results(status: "failed", error: "\"RuntimeError: engine stopped\"")))
        XCTAssertFalse(vm.running)
        XCTAssertEqual(vm.lastError, "RuntimeError: engine stopped")
    }
}
