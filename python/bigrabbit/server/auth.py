"""An API key for the whole server.

Off unless a key is configured. With one, every route needs it except the health
probe, the sign-in page and the web UI's static files: the OpenAI and Anthropic
surfaces, Safety, stats, and the admin API that loads, deletes and downloads models.

A client proves it has the key one of three ways:
  Authorization: Bearer <key>      what OpenAI clients and Claude Code send
  x-api-key: <key>                 what Anthropic SDKs send
  the `br_session` cookie          what POST /admin/api/login gives a browser

The cookie is an HMAC of a fixed label under the key, not the key: a page script
cannot read it (HttpOnly), it is not sent cross-site (SameSite=Strict), and changing
the key ends every session with no state kept here.

The key comes from `--api-key`, else BR_API_KEY, else `auth.api_key` in the settings
file the Mac app writes (~/.bigrabbit/settings.json, or under BR_BASE_PATH), so a
server the app starts and a `br launch` in a terminal agree without being told twice.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
from urllib.parse import quote

COOKIE = "br_session"
MIN_LENGTH = 8
_OPEN = ("/health", "/admin/login", "/admin/api/login", "/favicon.ico")
_OPEN_PREFIXES = ("/admin/static/",)


def settings_path() -> Path:
    base = os.environ.get("BR_BASE_PATH") or str(Path.home() / ".bigrabbit")
    return Path(base).expanduser() / "settings.json"


def validate(key: str) -> str:
    if len(key) < MIN_LENGTH or any(c.isspace() for c in key) or not key.isprintable():
        raise ValueError(f"an API key is at least {MIN_LENGTH} characters with no spaces")
    return key


def resolve_api_key(explicit: str | None = None) -> str | None:
    """The configured key, or None when the server is open. Raises ValueError for a key
    too weak to be one: starting open after the user asked for a key would be worse."""
    for candidate in (explicit, os.environ.get("BR_API_KEY")):
        if candidate:
            return validate(candidate)
    try:
        saved = json.loads(settings_path().read_text()).get("auth", {}).get("api_key")
    except (OSError, ValueError, AttributeError):
        return None
    return validate(saved) if isinstance(saved, str) and saved else None


def session_token(key: str) -> str:
    return hmac.new(key.encode(), b"br-session-v1", hashlib.sha256).hexdigest()


def _same(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8", "replace"), b.encode("utf-8", "replace"))


class ApiKeyAuth:
    """ASGI middleware. Pure ASGI, not BaseHTTPMiddleware: replies here stream."""

    def __init__(self, app, key: str):
        self.app = app
        self.key = validate(key)
        self.token = session_token(self.key)

    def matches(self, presented: str | None) -> bool:
        return bool(presented) and _same(presented, self.key)

    def _authorized(self, scope) -> bool:
        cookies = ""
        for name, value in scope.get("headers", ()):
            if name == b"authorization":
                scheme, _, given = value.decode("latin-1").partition(" ")
                if scheme.lower() == "bearer" and self.matches(given.strip()):
                    return True
            elif name == b"x-api-key":
                if self.matches(value.decode("latin-1").strip()):
                    return True
            elif name == b"cookie":
                cookies = value.decode("latin-1")
        for part in cookies.split(";"):
            name, _, value = part.strip().partition("=")
            if name == COOKIE and _same(value, self.token):
                return True
        return False

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        if (scope["type"] == "http" and (scope.get("method") == "OPTIONS" or path in _OPEN
                                         or path.startswith(_OPEN_PREFIXES))) or self._authorized(scope):
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 4401})
            return
        if scope.get("method") == "GET" and path.startswith("/admin") and not path.startswith("/admin/api/"):
            # A person in a browser: take them to the sign-in page and back.
            target = "/admin/login?next=" + quote(path, safe="/")
            await send({"type": "http.response.start", "status": 303,
                        "headers": [(b"location", target.encode()), (b"cache-control", b"no-store")]})
            await send({"type": "http.response.body", "body": b""})
            return
        message = "Missing or invalid API key. Send it as 'Authorization: Bearer <key>' or 'x-api-key: <key>'."
        if path.startswith("/v1/messages"):
            body = {"type": "error", "error": {"type": "authentication_error", "message": message}}
        else:
            body = {"error": {"message": message, "type": "invalid_request_error", "code": "invalid_api_key"}}
        payload = json.dumps(body).encode()
        await send({"type": "http.response.start", "status": 401, "headers": [
            (b"content-type", b"application/json"), (b"content-length", str(len(payload)).encode()),
            (b"www-authenticate", b"Bearer"), (b"cache-control", b"no-store")]})
        await send({"type": "http.response.body", "body": payload})


LOGIN_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BigRabbit - sign in</title>
<style>
  body { margin: 0; min-height: 100vh; display: grid; place-items: center; background: #15121e; color: #f1eefb;
         font: 15px -apple-system, system-ui, sans-serif; }
  form { width: 320px; padding: 28px; border-radius: 16px; background: #1f1b2d; border: 1px solid #2f2a44; }
  h1 { margin: 0 0 6px; font-size: 20px; } p { margin: 0 0 18px; color: #a9a3c2; }
  input { width: 100%; box-sizing: border-box; padding: 10px 12px; border-radius: 10px; border: 1px solid #3a3454;
          background: #15121e; color: inherit; font: inherit; }
  button { margin-top: 14px; width: 100%; padding: 10px; border: 0; border-radius: 999px; background: #a897ff;
           color: #15121e; font: inherit; font-weight: 600; cursor: pointer; }
  #error { min-height: 20px; margin-top: 10px; color: #ff8a8a; font-size: 13px; }
</style></head><body>
<form id="f"><h1>BigRabbit</h1><p>This server asks for its API key.</p>
<input id="k" type="password" autocomplete="current-password" placeholder="API key" autofocus required>
<button>Sign in</button><div id="error" role="alert"></div></form>
<script>
document.getElementById('f').addEventListener('submit', async (e) => {
  e.preventDefault();
  const r = await fetch('/admin/api/login', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                             body: JSON.stringify({api_key: document.getElementById('k').value})});
  if (r.ok) {
    const next = new URLSearchParams(location.search).get('next') || '/admin/';
    location.replace(next.startsWith('/admin') && !next.startsWith('//') ? next : '/admin/');
  } else { document.getElementById('error').textContent = 'That key is not the one this server was started with.'; }
});
</script></body></html>
"""
