"""The API key: what is closed when one is set, what stays open, and that nothing
changes when none is. Runs without weights: a model directory with nothing in it."""

import json

import pytest
from bigrabbit import agents
from bigrabbit.engine.config import EngineConfig
from bigrabbit.server import auth
from bigrabbit.server.app import build_app
from fastapi.testclient import TestClient

KEY = "correct-horse-battery"
CLOSED = [
    ("GET", "/v1/models"), ("GET", "/v1/stats"), ("GET", "/v1/safety/status"),
    ("POST", "/v1/chat/completions"), ("POST", "/v1/completions"), ("POST", "/v1/responses"),
    ("POST", "/v1/messages"), ("POST", "/v1/messages/count_tokens"),
    ("GET", "/admin/api/models"), ("GET", "/admin/api/global-settings"), ("GET", "/admin/api/stats"),
    ("POST", "/admin/api/models/anything/unload"), ("DELETE", "/admin/api/hf/models/anything"),
    ("POST", "/admin/api/hf/download"), ("GET", "/no/such/route"),
]


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("BR_BASE_PATH", str(tmp_path / "base"))
    monkeypatch.delenv("BR_API_KEY", raising=False)
    (tmp_path / "models").mkdir()
    return tmp_path


def _client(isolated, key):
    app = build_app(None, EngineConfig(engine="mlx"), model_dir=str(isolated / "models"), api_key=key)
    return TestClient(app, follow_redirects=False)


@pytest.mark.parametrize("method,path", CLOSED)
def test_every_route_is_closed_without_the_key(isolated, method, path):
    with _client(isolated, KEY) as client:
        assert client.request(method, path, json={}).status_code == 401
        assert client.request(method, path, json={}, headers={"Authorization": "Bearer wrong-key-123"}).status_code == 401
        assert client.request(method, path, json={}, headers={"x-api-key": KEY + "x"}).status_code == 401
        assert client.request(method, path, json={}, headers={"Authorization": f"Basic {KEY}"}).status_code == 401
        assert client.request(method, path, json={}, cookies={auth.COOKIE: KEY}).status_code == 401


@pytest.mark.parametrize("headers", [{"Authorization": f"Bearer {KEY}"}, {"authorization": f"bearer {KEY}"},
                                     {"x-api-key": KEY}])
def test_the_key_opens_the_api_either_way_clients_send_it(isolated, headers):
    with _client(isolated, KEY) as client:
        assert client.get("/v1/models", headers=headers).status_code == 200
        assert client.get("/admin/api/models", headers=headers).status_code == 200
        settings = client.get("/admin/api/global-settings", headers=headers).json()
        assert settings["auth_enabled"] is True and settings["auth"]["api_key_set"] is True


def test_the_refusal_is_in_each_api_s_own_shape(isolated):
    with _client(isolated, KEY) as client:
        openai = client.post("/v1/chat/completions", json={})
        assert openai.json()["error"]["code"] == "invalid_api_key"
        assert openai.headers["www-authenticate"] == "Bearer"
        anthropic = client.post("/v1/messages", json={})
        assert anthropic.json() == {"type": "error", "error": {
            "type": "authentication_error", "message": anthropic.json()["error"]["message"]}}
        assert KEY not in openai.text + anthropic.text


def test_the_health_probe_and_the_sign_in_page_stay_open(isolated):
    with _client(isolated, KEY) as client:
        assert client.get("/health").status_code == 200
        page = client.get("/admin/login")
        assert page.status_code == 200 and "API key" in page.text and KEY not in page.text
        assert client.options("/v1/chat/completions").status_code != 401


def test_a_browser_is_sent_to_sign_in_and_the_cookie_lets_it_back(isolated):
    with _client(isolated, KEY) as client:
        bounced = client.get("/admin/dashboard")
        assert bounced.status_code == 303 and bounced.headers["location"] == "/admin/login?next=/admin/dashboard"
        assert client.post("/admin/api/login", json={"api_key": "not-the-key"}).status_code == 401
        assert client.post("/admin/api/login", json={}).status_code == 401
        assert client.post("/admin/api/login", content=b"not json").status_code == 401
        assert client.get("/admin/api/models").status_code == 401  # failures set no cookie

        signed_in = client.post("/admin/api/login", json={"api_key": KEY})
        assert signed_in.status_code == 200
        cookie = signed_in.headers["set-cookie"]
        assert "HttpOnly" in cookie and "SameSite=strict" in cookie and KEY not in cookie
        assert client.get("/admin/api/models").status_code == 200
        assert client.get("/admin/dashboard").status_code == 200
        assert client.get("/v1/models").status_code == 200  # the chat page calls /v1 with the cookie


def test_a_session_from_another_key_is_refused(isolated):
    with _client(isolated, KEY) as client:
        client.cookies.set(auth.COOKIE, auth.session_token("some-other-key"))
        assert client.get("/admin/api/models").status_code == 401


def test_without_a_key_nothing_is_asked(isolated):
    with _client(isolated, None) as client:
        assert client.get("/v1/models").status_code == 200
        assert client.get("/admin/api/models", headers={"Authorization": "Bearer whatever"}).status_code == 200
        assert client.post("/admin/api/login", json={}).json() == {"status": "ok", "auth_enabled": False}
        assert client.get("/admin/login").status_code == 302
        assert client.get("/admin/api/global-settings").json()["auth_enabled"] is False


def test_where_the_key_comes_from(isolated, monkeypatch):
    assert auth.resolve_api_key() is None
    settings = isolated / "base" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"auth": {"api_key": "from-settings-file"}}))
    assert auth.resolve_api_key() == "from-settings-file"
    monkeypatch.setenv("BR_API_KEY", "from-environment")
    assert auth.resolve_api_key() == "from-environment"
    assert auth.resolve_api_key("from-the-flag") == "from-the-flag"
    settings.write_text(json.dumps({"auth": {"api_key": ""}}))
    monkeypatch.delenv("BR_API_KEY")
    assert auth.resolve_api_key() is None  # the app writes "" for "no key"
    settings.write_text("{ not json")
    assert auth.resolve_api_key() is None


@pytest.mark.parametrize("weak", ["short", "has a space in it", "tab\tseparated-key"])
def test_a_key_too_weak_to_be_one_is_refused_not_ignored(weak):
    with pytest.raises(ValueError):
        auth.resolve_api_key(weak)
    with pytest.raises(ValueError):
        auth.ApiKeyAuth(None, weak)


def test_serve_refuses_a_weak_key_instead_of_starting_open(isolated, capsys):
    from bigrabbit import cli

    assert cli.main(["serve", "--model-dir", str(isolated / "models"), "--api-key", "short"]) == 2
    assert "at least 8 characters" in capsys.readouterr().err


def test_launch_hands_the_agent_the_servers_key(isolated, monkeypatch, capsys):
    seen = []

    def fake_get(url, key=None):
        seen.append(key)
        return {"data": [{"id": "m"}]} if url.endswith("/models") else {"model": {"ctx": 32768}}

    monkeypatch.setattr(agents, "_get", fake_get)
    monkeypatch.setenv("BR_API_KEY", KEY)
    assert agents.launch("claude", "http://127.0.0.1:1919", dry_run=True) == 0
    assert seen == [KEY, KEY] and f"export ANTHROPIC_AUTH_TOKEN={KEY}" in capsys.readouterr().out
    assert agents.launch("codex", "http://127.0.0.1:1919", dry_run=True) == 0
    assert f"export BR_API_KEY={KEY}" in capsys.readouterr().out
    assert agents.launch("opencode", "http://127.0.0.1:1919", dry_run=True) == 0
    assert f'"apiKey": "{KEY}"' in capsys.readouterr().out

    monkeypatch.delenv("BR_API_KEY")
    assert agents.launch("claude", "http://127.0.0.1:1919", dry_run=True) == 0
    assert "export ANTHROPIC_AUTH_TOKEN=br" in capsys.readouterr().out
