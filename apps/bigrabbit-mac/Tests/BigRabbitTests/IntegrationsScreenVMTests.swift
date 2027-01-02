// The Integrations screen only offers commands to copy, so the command text
// is the feature: it must match what `br launch` accepts
// (python/bigrabbit/cli.py, python/bigrabbit/agents.py).

import XCTest
@testable import BigRabbit

final class IntegrationsScreenVMTests: XCTestCase {

    func testDefaultAddressNeedsNoFlags() {
        XCTAssertEqual(
            IntegrationsScreenVM.launchCommand(agent: .claude, host: "127.0.0.1", port: 1919, model: ""),
            "br launch claude"
        )
        XCTAssertEqual(
            IntegrationsScreenVM.launchCommand(agent: .codex, host: "127.0.0.1", port: 1919, model: ""),
            "br launch codex"
        )
        XCTAssertEqual(
            IntegrationsScreenVM.launchCommand(agent: .opencode, host: "127.0.0.1", port: 1919, model: ""),
            "br launch opencode"
        )
    }

    func testNonDefaultPortAddsServer() {
        // `br launch` assumes http://127.0.0.1:1919; without --server a
        // server on another port is reported as not running.
        XCTAssertEqual(
            IntegrationsScreenVM.launchCommand(agent: .claude, host: "127.0.0.1", port: 8964, model: ""),
            "br launch claude --server http://127.0.0.1:8964"
        )
    }

    func testNonLoopbackHostAddsServer() {
        XCTAssertEqual(
            IntegrationsScreenVM.launchCommand(agent: .codex, host: "192.168.1.20", port: 1919, model: ""),
            "br launch codex --server http://192.168.1.20:1919"
        )
        XCTAssertEqual(
            IntegrationsScreenVM.launchCommand(agent: .codex, host: "::1", port: 1919, model: ""),
            "br launch codex --server http://[::1]:1919"
        )
    }

    func testChosenModelAddsModelFlag() {
        XCTAssertEqual(
            IntegrationsScreenVM.launchCommand(
                agent: .opencode, host: "127.0.0.1", port: 8964, model: "org/Qwen4-27B-4bit"),
            "br launch opencode --server http://127.0.0.1:8964 --model org/Qwen4-27B-4bit"
        )
    }

    func testModelIdWithShellCharactersIsQuoted() {
        XCTAssertEqual(
            IntegrationsScreenVM.launchCommand(
                agent: .claude, host: "127.0.0.1", port: 1919, model: "my model (v2)"),
            "br launch claude --model 'my model (v2)'"
        )
        XCTAssertEqual(IntegrationsScreenVM.shellQuote("it's"), "'it'\"'\"'s'")
    }

    func testClaudeEnvRecipeNeedsNoKey() {
        let recipe = IntegrationsScreenVM.claudeEnvRecipe(host: "127.0.0.1", port: 8964, model: "m1")
        XCTAssertTrue(recipe.hasPrefix("env -u ANTHROPIC_API_KEY -u ANTHROPIC_OAUTH_TOKEN "))
        XCTAssertTrue(recipe.contains(" ANTHROPIC_BASE_URL=http://127.0.0.1:8964 "))
        // With no key set the token is the literal `br`, as in agents.py.
        XCTAssertTrue(recipe.contains(" ANTHROPIC_AUTH_TOKEN=br "))
        for tier in ["ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL",
                     "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL",
                     "CLAUDE_CODE_SUBAGENT_MODEL"] {
            XCTAssertTrue(recipe.contains(" \(tier)=m1 "), "\(tier) missing")
        }
        XCTAssertTrue(recipe.hasSuffix(" claude"))
    }

    func testClaudeRecipeCarriesTheServersKeyWhenItHasOne() {
        let open = IntegrationsScreenVM.claudeEnvRecipe(host: "127.0.0.1", port: 1919, model: "m")
        XCTAssertTrue(open.contains("ANTHROPIC_AUTH_TOKEN=br "))
        let keyed = IntegrationsScreenVM.claudeEnvRecipe(host: "127.0.0.1", port: 1919, model: "m",
                                                         apiKey: "s3cret-key-123")
        XCTAssertTrue(keyed.contains("ANTHROPIC_AUTH_TOKEN=s3cret-key-123 "), keyed)
        XCTAssertFalse(keyed.contains("ANTHROPIC_AUTH_TOKEN=br"))
    }

    func testApiKeyRulesMatchTheServers() {
        XCTAssertNil(ServerScreenVM.apiKeyProblem(""))
        XCTAssertNil(ServerScreenVM.apiKeyProblem("longenough"))
        XCTAssertNotNil(ServerScreenVM.apiKeyProblem("short"))
        XCTAssertNotNil(ServerScreenVM.apiKeyProblem("has a space in it"))
        let a = ServerScreenVM.generatedApiKey(), b = ServerScreenVM.generatedApiKey()
        XCTAssertEqual(a.count, 32)
        XCTAssertNotEqual(a, b)
        XCTAssertNil(ServerScreenVM.apiKeyProblem(a))
        XCTAssertNil(a.rangeOfCharacter(from: CharacterSet(charactersIn: "+/= ")))
    }

    func testTheChildGetsTheKeyInItsEnvironmentAndAnOpenServerGetsNone() {
        let inherited = ["PATH": "/usr/bin", "BR_API_KEY": "left-over-from-a-shell"]
        XCTAssertEqual(ServerProcess.childEnvironment(inherited, apiKey: "the-real-key")["BR_API_KEY"], "the-real-key")
        XCTAssertNil(ServerProcess.childEnvironment(inherited, apiKey: nil)["BR_API_KEY"])
        XCTAssertNil(ServerProcess.childEnvironment(inherited, apiKey: "")["BR_API_KEY"])
        XCTAssertEqual(ServerProcess.childEnvironment(inherited, apiKey: nil)["PATH"], "/usr/bin")
    }
}
