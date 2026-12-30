// The wire contract of /admin/api/global-settings as the app uses it.
//
// Read side: the server reports its log level under a nested `server` block,
// alongside keys the app does not decode. Write side: the patch body is flat
// and snake-cased, and a field left nil must be absent from it, because the
// server treats every key present as an edit.

import XCTest
@testable import BigRabbit

final class GlobalSettingsSamplingTests: XCTestCase {

    private let decoder: JSONDecoder = {
        let d = JSONDecoder()
        d.keyDecodingStrategy = .convertFromSnakeCase
        return d
    }()

    private let encoder: JSONEncoder = {
        let e = JSONEncoder()
        e.keyEncodingStrategy = .convertToSnakeCase
        e.outputFormatting = [.sortedKeys]
        return e
    }()

    private func encoded(_ patch: GlobalSettingsPatch) throws -> [String: Any] {
        try XCTUnwrap(
            JSONSerialization.jsonObject(with: try encoder.encode(patch)) as? [String: Any]
        )
    }

    // MARK: - Decode

    func testDecodesLogLevelFromTheServersResponse() throws {
        // The shape the server sends: launch-configuration echoes and nulls
        // the app ignores, with the one value it reads.
        let json = """
        {
            "auth_enabled": false,
            "app_name": "BigRabbit",
            "single_model": false,
            "server": {
                "host": "127.0.0.1",
                "port": 1919,
                "log_level": "warning",
                "server_aliases": [],
                "sse_keepalive_mode": "chunk",
                "auto_start_on_launch": null,
                "max_audio_upload_size": null
            },
            "model": {"model_dirs": ["/Users/test/models"], "model_dir": "/Users/test/models", "model_fallback": false},
            "scheduler": {"max_concurrent_requests": 8},
            "auth": {"auth_enabled": false, "api_key_set": false}
        }
        """.data(using: .utf8)!

        let dto = try decoder.decode(GlobalSettingsDTO.self, from: json)
        XCTAssertEqual(dto.server.logLevel, "warning")
        // Blocks the server does not send decode as absent, not as errors.
        XCTAssertNil(dto.huggingface)
        XCTAssertNil(dto.modelscope)
    }

    func testDecodeNeedsOnlyTheLogLevelInTheServerBlock() throws {
        let json = """
        {"server": {"log_level": "info"}}
        """.data(using: .utf8)!

        XCTAssertEqual(try decoder.decode(GlobalSettingsDTO.self, from: json).server.logLevel, "info")
    }

    // MARK: - Patch encode

    func testPatchEncodesLogLevelAsSnakeCaseFlatKey() throws {
        let json = try encoded(GlobalSettingsPatch(logLevel: "debug"))

        XCTAssertEqual(json["log_level"] as? String, "debug")
        XCTAssertEqual(json.count, 1, "nothing but the edited key may be sent: \(json)")
    }

    func testPatchOmitsEveryNilField() throws {
        XCTAssertTrue(try encoded(GlobalSettingsPatch()).isEmpty)
    }

    func testPatchEncodesPortAlone() throws {
        let json = try encoded(GlobalSettingsPatch(port: 9000))

        XCTAssertEqual(json["port"] as? Int, 9000)
        XCTAssertEqual(json.count, 1)
    }

    func testPatchEncodesMirrorKeysFlat() throws {
        var patch = GlobalSettingsPatch()
        patch.hfEndpoint = "https://hf-mirror.example"
        patch.msEndpoint = ""

        let json = try encoded(patch)
        XCTAssertEqual(json["hf_endpoint"] as? String, "https://hf-mirror.example")
        // An empty string is an edit ("use the default"), not an omission.
        XCTAssertEqual(json["ms_endpoint"] as? String, "")
        XCTAssertEqual(json.count, 2)
    }
}
