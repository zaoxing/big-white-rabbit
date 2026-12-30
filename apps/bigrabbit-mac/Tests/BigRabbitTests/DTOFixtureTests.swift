// Round-trip JSON fixtures captured from a live BigRabbit server through each
// DTO's Codable decoder. The signal we want is "server JSON changed shape
// in a way the Swift app can't decode" — the fixture lives in git, so a
// passing test means the wire contract is unchanged.
//
// Fixtures were captured via curl against the running server (see
// docs/Fixtures/README inline note below) and sanitized: API keys
// redacted, real paths replaced with `/Users/test/...`, LAN IPs swapped
// for the RFC 5737 documentation range (192.0.2.x).
//
// To re-capture (e.g., after intentional server-side wire changes):
//   PORT=<port> KEY=<api-key> COOKIES=$(mktemp)
//   curl -s -c "$COOKIES" -X POST "http://127.0.0.1:$PORT/admin/api/login" \
//        -H "Content-Type: application/json" \
//        -d "{\"api_key\":\"$KEY\",\"remember\":true}"
//   curl -s -b "$COOKIES" "http://127.0.0.1:$PORT/admin/api/<endpoint>" \
//        | python3 -m json.tool > Fixtures/<name>.json
// Then re-sanitize before committing.

import XCTest
@testable import BigRabbit

final class DTOFixtureTests: XCTestCase {

    // Matches the JSONDecoder config in BRClient: snake_case keys → camelCase
    // Codable members. Any DTO that the real client decodes must round-trip
    // here too.
    private static func makeDecoder() -> JSONDecoder {
        let dec = JSONDecoder()
        dec.keyDecodingStrategy = .convertFromSnakeCase
        return dec
    }

    private func fixture(_ name: String) throws -> Data {
        let dir = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures")
        let url = dir.appendingPathComponent("\(name).json")
        return try Data(contentsOf: url)
    }

    func testUsageDecodesPerModelTotalsAndUnknownSpeed() throws {
        // The shape the server sends. `enabled`, `available`,
        // `dropped_requests` and the always-empty `heatmap` are not decoded.
        let json = """
        {"enabled": true, "available": true, "dropped_requests": 0,
         "totals": {"model_id": null, "requests": 3, "total_tokens": 180,
                    "prompt_tokens": 150, "completion_tokens": 30,
                    "cached_tokens": 60, "generation_tps": 10.0,
                    "cache_efficiency": 0.4},
         "models": [{"model_id": "model-a", "requests": 2,
                     "total_tokens": 120, "prompt_tokens": 100,
                     "completion_tokens": 20, "cached_tokens": 60,
                     "generation_tps": null, "cache_efficiency": 0.6},
                    {"model_id": "model-b", "requests": 1,
                     "total_tokens": 60, "prompt_tokens": 50,
                     "completion_tokens": 10, "cached_tokens": 0,
                     "generation_tps": 12.5, "cache_efficiency": 0.0}],
         "heatmap": []}
        """
        let usage = try Self.makeDecoder().decode(UsageHistoryDTO.self, from: Data(json.utf8))
        XCTAssertEqual(usage.totals.totalTokens, 180)
        XCTAssertNil(usage.totals.modelId)
        XCTAssertEqual(usage.models.map(\.modelId), ["model-a", "model-b"])
        XCTAssertNil(usage.models.first?.generationTps)

        // The server's `totals` always covers every model, so the tiles for
        // one model come from that model's row.
        XCTAssertEqual(UsageHistoryView.totals(in: usage, for: "").requests, 3)
        XCTAssertEqual(UsageHistoryView.totals(in: usage, for: "model-b").requests, 1)
        XCTAssertEqual(UsageHistoryView.totals(in: usage, for: "model-b").totalTokens, 60)
        XCTAssertEqual(UsageHistoryView.rows(in: usage, for: "").count, 2)
        XCTAssertEqual(UsageHistoryView.rows(in: usage, for: "model-a").map(\.modelId), ["model-a"])
    }

    func testUsageDecodesWithoutTheKeysTheAppIgnores() throws {
        let json = """
        {"totals": {"requests": 0, "total_tokens": 0, "prompt_tokens": 0,
                    "completion_tokens": 0, "cached_tokens": 0,
                    "generation_tps": null, "cache_efficiency": 0.0},
         "models": []}
        """
        let usage = try Self.makeDecoder().decode(UsageHistoryDTO.self, from: Data(json.utf8))
        XCTAssertTrue(usage.models.isEmpty)
        XCTAssertEqual(usage.totals.requests, 0)
    }

    // MARK: - Stats

    func testStatsSessionFixtureDecodes() throws {
        let data = try fixture("stats-session")
        let stats = try Self.makeDecoder().decode(StatsDTO.self, from: data)

        // active_models is the structure Status renders; nested fields can
        // be nil but the wrapper must always decode.
        XCTAssertNotNil(stats.activeModels)
        // This capture predates the memory block and per-model in_flight;
        // both are optional and must decode as absent.
        XCTAssertNil(stats.memory)
    }

    func testStatsDecodesMemoryAndInFlight() throws {
        // What the server sends for the Model Memory row and the Active Now
        // badges.
        let stats = try Self.makeDecoder().decode(StatsDTO.self, from: try fixture("br-stats"))

        let memory = try XCTUnwrap(stats.memory)
        XCTAssertGreaterThan(memory.budgetBytes, 0)
        XCTAssertGreaterThanOrEqual(memory.residentBytes, 0)
        let model = try XCTUnwrap(stats.activeModels.models.first)
        XCTAssertEqual(model.inFlight, 0)
        XCTAssertEqual(model.estimatedSizeFormatted, "371.4 MB")
    }

    // MARK: - Server info

    func testServerInfoFixtureDecodes() throws {
        let data = try fixture("server-info")
        let info = try Self.makeDecoder().decode(ServerInfoDTO.self, from: data)

        XCTAssertFalse(info.host.isEmpty,
                       "ServerInfo.host must be present — drives Settings → Listen Address.")
        XCTAssertGreaterThan(info.port, 0)
    }

    // MARK: - Global settings

    func testGlobalSettingsFixtureDecodes() throws {
        let data = try fixture("global-settings")
        let settings = try Self.makeDecoder().decode(GlobalSettingsDTO.self, from: data)

        // What the Server and Downloads screens read.
        XCTAssertFalse(settings.server.logLevel.isEmpty, "server.log_level missing")
        XCTAssertNotNil(settings.huggingface,   "huggingface block missing")
        XCTAssertNotNil(settings.modelscope,    "modelscope block missing")
    }

    // MARK: - Models list

    func testModelsListFixtureDecodes() throws {
        let data = try fixture("models")
        let list = try Self.makeDecoder().decode(ListModelsResponse.self, from: data)

        // The fixture was captured with at least one model in the library.
        // Future re-captures could be empty, so just assert the array
        // structure decoded — not that it has entries.
        XCTAssertNotNil(list.models)
        // Sanity-check the first entry's shape if present.
        if let first = list.models.first {
            XCTAssertFalse(first.id.isEmpty, "ModelDTO.id must be non-empty.")
            XCTAssertEqual(first.displayName, "deepsweet/Qwen3.6-27B-UD-MLX-4bit")
        }
    }

    // MARK: - Profile list (per-model)

    func testModelProfilesFixtureDecodes() throws {
        let data = try fixture("model-profiles")
        let resp = try Self.makeDecoder().decode(ProfileListResponse.self, from: data)
        XCTAssertNotNil(resp.profiles,
                        "Profiles array must be present even when empty.")
    }
}
