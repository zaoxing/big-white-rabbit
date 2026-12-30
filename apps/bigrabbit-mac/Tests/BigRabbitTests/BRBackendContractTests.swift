// Does the br backend answer the shapes this app decodes?
//
// `DTOFixtureTests` guards the same DTOs against fixtures captured from an
// oMLX server. Those pass whether or not br agrees, because br is a
// different backend with its own handlers — so every screen could be broken
// against the server this app actually ships with and the suite would stay
// green. That is not hypothetical: it is how `/admin/api/models` came to
// omit `is_loading` and `estimated_size`, and `/admin/api/stats` to return
// `uptime_s` where `StatsDTO` requires `uptime_seconds` — each one enough to
// make the decode throw and blank the whole screen, since a Swift `Decodable`
// fails the entire value on one missing non-optional key.
//
// The fixtures here are captured from a live `br serve --model-dir …`:
//
//   .venv/bin/python -m bigrabbit.cli serve --model-dir ./models --port 1919
//   python3 tools/capture_br_fixtures.py
//
// Re-capture after any intentional change to `bigrabbit/server/webui/routes.py`.

import XCTest
@testable import BigRabbit

final class BRBackendContractTests: XCTestCase {

    /// Matches BRClient's decoder exactly; a test that decoded differently
    /// from the client would prove nothing about the client.
    private static func makeDecoder() -> JSONDecoder {
        let dec = JSONDecoder()
        dec.keyDecodingStrategy = .convertFromSnakeCase
        return dec
    }

    private func fixture(_ name: String) throws -> Data {
        let dir = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures")
        return try Data(contentsOf: dir.appendingPathComponent("\(name).json"))
    }

    private func decode<T: Decodable>(_ type: T.Type, _ fixtureName: String) throws -> T {
        let data = try fixture(fixtureName)
        do {
            return try Self.makeDecoder().decode(type, from: data)
        } catch let DecodingError.keyNotFound(key, ctx) {
            XCTFail("""
                \(fixtureName).json is missing "\(key.stringValue)", which \
                \(type) requires. The whole response is discarded, so the \
                screen reading it renders nothing. Path: \(ctx.codingPath.map(\.stringValue))
                """)
            throw DecodingError.keyNotFound(key, ctx)
        } catch let DecodingError.typeMismatch(expected, ctx) {
            XCTFail("""
                \(fixtureName).json has the wrong type for \
                \(ctx.codingPath.map(\.stringValue)): \(type) expects \(expected).
                """)
            throw DecodingError.typeMismatch(expected, ctx)
        }
    }

    // MARK: - Status screen + menubar

    func testServerInfoDecodes() throws {
        let info = try decode(ServerInfoDTO.self, "br-server-info")
        XCTAssertFalse(info.host.isEmpty)
        XCTAssertGreaterThan(info.port, 0)
    }

    func testStatsDecodes() throws {
        // StatsDTO backs both StatusScreen and the typed menubar poller.
        _ = try decode(StatsDTO.self, "br-stats")
    }

    func testDeviceInfoDecodes() throws {
        let info = try decode(DeviceInfoDTO.self, "br-device-info")
        // The bench screens print these; all three are optional, so a
        // fixture without them would still decode and prove nothing.
        XCTAssertEqual(info.chipName, "Apple M1 Max")
        XCTAssertEqual(info.memoryGb, 64)
        XCTAssertEqual(info.gpuCores, 24)
    }

    func testApiStatusCarriesTheMenubarCounters() throws {
        // The menubar poller decodes /api/status with its own key mapping,
        // and every field is optional: assert the values, not just success.
        let stats = try JSONDecoder().decode(
            MenubarStatsPoller.Stats.self, from: try fixture("br-api-status"))
        XCTAssertEqual(stats.totalRequests, 4)
        XCTAssertEqual(stats.totalPromptTokens, 1200)
        XCTAssertEqual(stats.totalCachedTokens, 300)
        XCTAssertEqual(stats.cacheEfficiency, 0.25)
        XCTAssertEqual(stats.avgPrefillTps, 812.5)
        XCTAssertEqual(stats.avgGenerationTps, 96.4)
    }

    // MARK: - Models screen

    func testModelListDecodes() throws {
        let list = try decode(ListModelsResponse.self, "br-models")
        XCTAssertFalse(list.models.isEmpty, "fixture captured with no models visible")
        for m in list.models {
            XCTAssertFalse(m.id.isEmpty)
        }
    }

    // MARK: - Server screen

    func testGlobalSettingsDecodes() throws {
        _ = try decode(GlobalSettingsDTO.self, "br-global-settings")
    }

    // MARK: - Logs screen

    func testLogsDecodes() throws {
        let logs = try decode(LogsDTO.self, "br-logs")
        XCTAssertFalse(logs.logs.isEmpty)
    }

    // MARK: - Usage history

    func testUsageDecodes() throws {
        _ = try decode(UsageHistoryDTO.self, "br-usage")
    }
}
