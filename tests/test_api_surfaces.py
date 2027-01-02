"""Reasoning, /v1/responses, /v1/completions, count_tokens, /v1/stats, monitor, launch."""

import io
import json
import pathlib
from collections import deque

import pytest
from bigrabbit.server.reasoning import split_reasoning, wants_reasoning
from bigrabbit.server.responses_api import ResponsesRequest, to_chat_request

MODEL = pathlib.Path("models/Qwen3-0.6B-4bit")
needs_model = pytest.mark.skipif(not (MODEL / "model.safetensors").exists(), reason="needs Qwen3-0.6B-4bit")
TOOL = {"name": "get_weather", "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}


# --- reasoning ------------------------------------------------------------------------


@pytest.mark.parametrize("text,prompt,want", [
    ("<think>\nab\n</think>\n\nhi", "", ("ab", "hi")),
    ("ab\n</think>\n\nhi <think>", "x<think>\n", ("ab", "hi <think>")),
    ("plain < answer", "", ("", "plain < answer")),
    ("<think>\ncut off", "", ("cut off", "")),
    ("<thi", "", ("", "<thi")),
    ("<think>a</think>", "", ("a", "")),
    ("", "", ("", "")),
])
def test_reasoning_split_does_not_depend_on_chunking(text, prompt, want):
    from bigrabbit.server.reasoning import ReasoningSplitter

    assert split_reasoning(text, True, prompt) == want
    for size in (1, 2, 3, 5):
        s = ReasoningSplitter(True, prompt)
        parts = [s.push(text[i: i + size]) for i in range(0, len(text), size)] + [s.flush()]
        assert ("".join(a for a, _ in parts), "".join(b for _, b in parts)) == want


def test_reasoning_is_opt_in():
    assert split_reasoning("<think>a</think>b", False) == ("", "<think>a</think>b")
    assert not wants_reasoning(None) and not wants_reasoning("none") and wants_reasoning("low")
    assert not wants_reasoning("high", {"enable_thinking": False})
    assert wants_reasoning(None, {"enable_thinking": True})


# --- Responses conversion ---------------------------------------------------------------


def test_codex_shaped_input_becomes_one_turn_per_speaker():
    req = to_chat_request(ResponsesRequest(
        instructions="Be brief.", tools=[{"type": "function", **TOOL}, {"type": "web_search"}],
        input=[
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Sandboxed."}]},
            {"role": "user", "content": [{"type": "input_text", "text": "Weather?"}]},
            {"type": "reasoning", "summary": []},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Checking."}]},
            {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": "{\"city\": \"Rome\"}"},
            {"type": "function_call", "call_id": "c2", "name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": "sun"},
            {"type": "function_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "snow"}]},
        ]))
    assert [(m.role, m.content) for m in req.messages] == [
        ("system", "Be brief.\n\nSandboxed."), ("user", "Weather?"), ("assistant", "Checking."),
        ("tool", "sun"), ("tool", "snow")]
    assert [c["id"] for c in req.messages[2].tool_calls] == ["c1", "c2"]
    assert [t.function.name for t in req.tools] == ["get_weather"]


def test_system_turns_inside_messages_join_the_system_prompt():
    """Claude Code 2.1 sends them; refusing cost it a retry on every request."""
    from bigrabbit.server import anthropic_schemas as A
    from bigrabbit.server.anthropic_api import _message_pairs, _native_messages

    req = A.MessagesRequest(max_tokens=1, system="One.", messages=[
        {"role": "user", "content": "Hi"}, {"role": "system", "content": [{"type": "text", "text": "Two."}]},
        {"role": "assistant", "content": "Yes?"}, {"role": "user", "content": "Go"}])
    want = [("system", "One.\n\nTwo."), ("user", "Hi"), ("assistant", "Yes?"), ("user", "Go")]
    assert _message_pairs(req) == want
    assert [(m["role"], m["content"]) for m in _native_messages(req)] == want
    with pytest.raises(ValueError, match="user or assistant turn"):
        A.MessagesRequest(max_tokens=1, messages=[{"role": "system", "content": "Two."}])


# --- served -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def client():
    if not (MODEL / "model.safetensors").exists():
        pytest.skip("needs Qwen3-0.6B-4bit")
    from bigrabbit.engine.config import EngineConfig
    from bigrabbit.server.app import build_app
    from fastapi.testclient import TestClient

    app = build_app(None, EngineConfig(engine="mlx", n_ctx=2048, mlx_prefix_cache=True, prefix_cache_min_tokens=16),
                    mlx_model_path=str(MODEL))
    with TestClient(app) as c:
        yield c


def events(response):
    out = []
    for block in response.text.strip().split("\n\n"):
        data = next(line[6:] for line in block.splitlines() if line.startswith("data: "))
        if data != "[DONE]":
            out.append(json.loads(data))
    return out


ASK = {"messages": [{"role": "user", "content": "What is 2+2? Answer with the number."}], "temperature": 0}


def test_chat_returns_the_trace_only_when_asked(client):
    plain = client.post("/v1/chat/completions", json={**ASK, "max_tokens": 200}).json()["choices"][0]["message"]
    assert "reasoning_content" not in plain and "4" in plain["content"]
    body = {**ASK, "max_tokens": 600, "reasoning_effort": "low"}
    choice = client.post("/v1/chat/completions", json=body).json()["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert choice["message"]["reasoning_content"] and "4" in choice["message"]["content"]
    assert "think>" not in choice["message"]["content"] + choice["message"]["reasoning_content"]
    deltas = [e["choices"][0]["delta"] for e in events(client.post(
        "/v1/chat/completions", json={**body, "stream": True}))]
    for field in ("reasoning_content", "content"):
        assert "".join(d.get(field, "") for d in deltas) == choice["message"][field]


def test_messages_returns_a_thinking_block(client):
    body = {**ASK, "max_tokens": 600, "thinking": {"type": "enabled", "budget_tokens": 512}}
    whole = client.post("/v1/messages", json=body).json()["content"]
    assert [b["type"] for b in whole] == ["thinking", "text"]
    stream = events(client.post("/v1/messages", json={**body, "stream": True}))
    starts = [(e["index"], e["content_block"]["type"]) for e in stream if e["type"] == "content_block_start"]
    assert starts == [(0, "thinking"), (1, "text")]
    assert [e["index"] for e in stream if e["type"] == "content_block_stop"] == [0, 1]
    deltas = [e["delta"] for e in stream if e["type"] == "content_block_delta"]
    assert "".join(d.get("thinking", "") for d in deltas) == whole[0]["thinking"]
    assert "".join(d.get("text", "") for d in deltas) == whole[1]["text"]


def test_count_tokens_counts_what_messages_sends(client):
    body = {**ASK, "system": "Be brief.", "tools": [{"name": "t", "input_schema": {"type": "object"}}]}
    counted = client.post("/v1/messages/count_tokens", json=body).json()["input_tokens"]
    sent = client.post("/v1/messages", json={**body, "max_tokens": 1}).json()["usage"]["input_tokens"]
    assert counted == sent > 0


@needs_model
def test_streams_count_tokens_when_asked(client):
    options = {"stream": True, "stream_options": {"include_usage": True}}
    for path, prompt in (
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Count to nine."}]}),
        ("/v1/completions", {"prompt": "one two three"}),
    ):
        body = {**prompt, "max_tokens": 6, "temperature": 0}
        usage = client.post(path, json=body).json()["usage"]
        assert usage["completion_tokens"] == 6
        *chunks, last = events(client.post(path, json={**body, **options}))
        assert last["usage"] == usage and last["choices"] == [] and last["id"] == chunks[0]["id"]
        assert all(c["usage"] is None and c["choices"] for c in chunks)
        assert chunks[-1]["choices"][0]["finish_reason"] == "length"
        assert not any("usage" in c for c in events(client.post(path, json={**body, "stream": True})))


def test_responses_stream_and_body_agree(client):
    body = {"input": "Say hello in one word.", "max_output_tokens": 30, "temperature": 0}
    whole = client.post("/v1/responses", json=body).json()
    assert whole["status"] == "completed" and whole["usage"]["output_tokens"] > 0
    text = whole["output"][0]["content"][0]["text"]
    stream = events(client.post("/v1/responses", json={**body, "stream": True}))
    assert [e["sequence_number"] for e in stream] == list(range(len(stream)))
    assert [e["type"] for e in stream][:4] == [
        "response.created", "response.in_progress", "response.output_item.added", "response.content_part.added"]
    assert "".join(e["delta"] for e in stream if e["type"] == "response.output_text.delta") == text
    assert stream[-1]["type"] == "response.completed"
    assert stream[-1]["response"]["output"][0]["content"][0]["text"] == text


def test_responses_parse_with_the_openai_sdk(client):
    """The SDK's own models are the contract Codex and every other client reads."""
    openai = pytest.importorskip("openai")
    from openai.types.responses import Response, ResponseStreamEvent
    from pydantic import TypeAdapter

    assert openai
    body = {"input": "What is the weather in Rome? Use the tool.", "tools": [{"type": "function", **TOOL}],
            "max_output_tokens": 400, "temperature": 0, "reasoning": {"effort": "low"}}
    parsed = Response.model_validate(client.post("/v1/responses", json=body).json())
    assert [i.type for i in parsed.output if i.type != "message"] == ["reasoning", "function_call"]
    call = next(i for i in parsed.output if i.type == "function_call")
    assert call.name == "get_weather" and json.loads(call.arguments) == {"city": "Rome"}
    adapter = TypeAdapter(ResponseStreamEvent)
    kinds = [adapter.validate_python(e).type for e in events(
        client.post("/v1/responses", json={**body, "stream": True}))]
    assert "response.function_call_arguments.done" in kinds and kinds[-1] == "response.completed"


def test_a_truncated_response_says_so(client):
    body = client.post("/v1/responses", json={"input": "Count to one hundred.", "max_output_tokens": 5}).json()
    assert body["status"] == "incomplete" and body["incomplete_details"] == {"reason": "max_output_tokens"}


@pytest.mark.parametrize("path,body", [
    ("/v1/responses", {"input": "x", "background": True}),
    ("/v1/responses", {"input": "x", "previous_response_id": "resp_1"}),
    ("/v1/responses", {"input": "x", "max_output_tokens": 0}),
    ("/v1/completions", {"prompt": "x", "logprobs": 1}),
    ("/v1/completions", {"prompt": ["a", "b"]}),
    ("/v1/completions", {"prompt": "x", "max_tokens": 0}),
])
def test_what_cannot_be_honoured_is_refused(client, path, body):
    assert client.post(path, json=body).status_code == 400


def test_completions_continue_the_raw_prompt(client):
    body = {"prompt": "one two three four five six", "max_tokens": 6, "temperature": 0}
    whole = client.post("/v1/completions", json=body).json()
    choice = whole["choices"][0]
    assert "seven" in choice["text"] and choice["finish_reason"] == "length"
    assert whole["usage"]["completion_tokens"] == 6
    stream = events(client.post("/v1/completions", json={**body, "stream": True}))
    assert "".join(e["choices"][0]["text"] for e in stream) == choice["text"]
    assert stream[-1]["choices"][0]["finish_reason"] == "length"
    stopped = client.post("/v1/completions", json={**body, "stop": " eight", "echo": True}).json()["choices"][0]
    assert stopped["text"].startswith(body["prompt"]) and "eight" not in stopped["text"]


def test_stats_count_every_surface(client):
    before = client.get("/v1/stats").json()
    client.post("/v1/responses", json={"input": "hi", "max_output_tokens": 4})
    client.post("/v1/completions", json={"prompt": "hi", "max_tokens": 4})
    client.post("/v1/completions", json={"prompt": "hi", "max_tokens": 4, "stream": True})
    now = client.get("/v1/stats").json()
    assert now["instance_id"] == before["instance_id"]
    assert now["requests"]["successful"] - before["requests"]["successful"] == 3
    assert now["requests"]["running"] == 0
    assert now["engine"]["output_tokens_total"] > before["engine"]["output_tokens_total"]
    assert 0 < now["latency"]["ttft_ms"]["p50"] <= now["latency"]["ttft_ms"]["p95"]
    assert now["memory"]["active_bytes"] > 0 and now["safety"] == "off"

    from bigrabbit.monitor import rates, render

    rate = rates(before, now)
    assert rate["output_tps"] > 0
    assert "tok/s" in render(now, rate, deque([rate["output_tps"]]))
    assert rates({**before, "instance_id": "other"}, now) is None


# --- commands -----------------------------------------------------------------------------


@pytest.fixture
def fake_server(monkeypatch):
    from bigrabbit import agents

    def get(url, key=None):
        return {"data": [{"id": "my-model"}]} if url.endswith("/models") else {"model": {"ctx": 8192}}

    monkeypatch.setattr(agents, "_get", get)
    return agents


@pytest.mark.parametrize("agent", ["claude", "codex", "opencode"])
def test_launch_points_the_agent_here_and_drops_cloud_keys(fake_server, monkeypatch, agent):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-cloud")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-cloud")
    monkeypatch.setattr(fake_server.shutil, "which", lambda name: f"/bin/{name}")
    seen = {}
    monkeypatch.setattr(fake_server.os, "execvpe", lambda file, argv, env: seen.update(argv=argv, env=env))
    fake_server.launch(agent, "http://127.0.0.1:1919/v1", ["--extra"])
    assert seen["argv"][0] == agent and seen["argv"][-1] == "--extra"
    assert "sk-cloud" not in seen["env"].values()
    text = " ".join(seen["argv"]) + json.dumps({k: v for k, v in seen["env"].items() if "127.0.0.1:1919" in v})
    assert "http://127.0.0.1:1919" in text and "/v1/v1" not in text


def test_an_agent_is_told_to_use_the_provider_it_is_given():
    """The provider an agent is pointed at must be the one defined beside it: a rename once
    left codex selecting `br` while defining `bigrabbit`, and nothing here noticed."""
    from bigrabbit import agents

    argv, _ = agents.AGENTS["codex"]("http://h:1", "m", 8192)
    settings = dict(a.split("=", 1) for a in argv[argv.index("-c") + 1::2])
    chosen = json.loads(settings["model_provider"])
    assert f"model_providers.{chosen}.base_url" in settings
    _, env = agents.AGENTS["opencode"]("http://h:1", "m", 8192)
    config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
    assert config["model"].split("/", 1)[0] in config["provider"]


def test_launch_refuses_an_unserved_model(fake_server, capsys):
    assert fake_server.launch("claude", "http://x", model="nope") == 2
    assert "my-model" in capsys.readouterr().err


def test_monitor_reports_a_missing_server(capsys):
    from bigrabbit.monitor import run

    assert run("http://127.0.0.1:9", 0.01, once=True, out=io.StringIO()) == 1
    assert "no statistics" in capsys.readouterr().err
