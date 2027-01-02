"""Single-process FastAPI app over one AsyncEngine.

No ZMQ, no worker processes. BigRabbit for Mac's multi-process topology exists to give each
tensor-parallel CUDA rank its own process and to keep a stream-owning scheduler off the
event loop; on unified memory there is one GPU and one context, and the decode loop is
already isolated on a thread (see engine/async_engine.py). So the whole server is one
process, and the "submit to backend" step is a direct call instead of an IPC hop.

Crash isolation is the tradeoff: a segfault in the engine takes the API down with it.
That is answered at the OS level (launchd/systemd restarting `br serve`), not by
rebuilding BigRabbit for Mac's in-app supervisor -- which is also why every binding raises
instead of aborting (see docs/llamacpp-notes.md).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request

from .._br_metal import Model
from ..engine.async_engine import AsyncEngine
from ..engine.config import (
    EngineConfig,
    RequestParams,
    StopSequenceFilter,
    normalize_stops,
)
from ..engine.metal_engine import MetalEngine
from ..engine.mlx_engine import MLXEngine
from ..engine.pool import ModelPoolBusy, ModelPoolError
from .anthropic_api import register_anthropic_routes
from .bench import BenchRunner
from .common import (
    count_tokens,
    counts_as_token,
    sse_response,
    submit_request,
    text_from_blocks,
)
from .completions_api import register_completions_routes
from .ctxbench import ContextBenchRunner
from .downloads import DownloadManager, HubIndex, ModelScopeIndex, MSFetcher
from .generation import Admitted, outcome_of
from .params import build_params
from .profiles import ProfileError, ProfileStore, normalise_sampling
from .reasoning import ReasoningSplitter, split_reasoning, wants_reasoning
from .responses_api import register_responses_routes
from .safety import (
    History,
    SafetyStopped,
    SafetySurface,
    SafetyTurn,
    safety_stopped_response,
)
from .schemas import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatMessage,
    Choice,
    ChunkChoice,
    Delta,
    FunctionCall,
    FunctionCallDelta,
    ModelCard,
    ModelList,
    ResponseMessage,
    ToolCall,
    ToolCallDelta,
    Usage,
    _rid,
    usage_payload,
)
from .stats import ServerStats, runtime_report
from .tools import (
    ParsedToolCall,
    ToolCallStreamParser,
    inject_tools,
    native_message,
    parse_tool_calls,
    render_assistant_turn,
    render_native,
    render_tool_response,
    resolve_tool_choice,
    tool_names,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOKENS = 512

# Single source for engine->protocol reason mapping (see server/reasons.py).
# Re-exported here so `from server.app import _FINISH_REASONS` keeps working
# for tests and so the two surfaces cannot drift.
from .reasons import FINISH_REASONS as _FINISH_REASONS  # noqa: F401, E402


def _openai_finish_reason(reason: str | None) -> str:
    return _FINISH_REASONS.get(reason or "", "stop")


def _message_text(msg: ChatMessage) -> str:
    """Flatten OpenAI content parts to text.

    Clients send either a bare string or a list of typed parts; anything that is not a
    text part (an image, an audio clip) has no meaning for a text-only engine, so it is
    dropped rather than stringified into the prompt as JSON noise.
    """
    if msg.content is None:
        return ""
    if isinstance(msg.content, str):
        return msg.content
    # Delegates to the shared helper so the ``type in (None, "text")``
    # predicate cannot drift between surfaces (see server/common.py).
    return text_from_blocks(msg.content)  # type: ignore[arg-type]


def _message_pairs(req: ChatCompletionRequest) -> list[tuple[str, str]]:
    """Flatten the conversation to `(role, text)` for the templater.

    Tool rendering is gated on `req.tools` OR replayed tool history: a follow-up
    turn may omit `tools` yet still carry `tool` roles / `tool_calls`, and those
    must still render as `<tool_response>` / `<tool_call>` so the model sees the
    trained shape. A pure chat (no `tools`, no `tool` roles, no `tool_calls`)
    still flattens exactly as Phase 2 did.
    """
    has_tool_history = any(
        mm.role == "tool" or (mm.role == "assistant" and mm.tool_calls)
        for mm in req.messages
    )
    tool_turn = bool(req.tools) or has_tool_history
    messages = list(req.messages)
    pairs: list[tuple[str, str]] = []
    i = 0
    while i < len(messages):
        m = messages[i]
        if tool_turn and m.role == "tool":
            # llama.cpp's chatml renderer would emit `<|im_start|>tool`, a role the
            # weights never saw; the template folds results into a user turn instead --
            # and folds a *run* of consecutive results into a single one, opening
            # `<|im_start|>user` only when the previous message was not a tool and
            # closing it only when the next one is not. A parallel-tool-call turn
            # therefore arrives as one user message holding several <tool_response>
            # blocks; emitting one turn per result would show the model a conversation
            # shape it was never trained on.
            run: list[str] = []
            while i < len(messages) and messages[i].role == "tool":
                run.append(render_tool_response(_message_text(messages[i])))
                i += 1
            pairs.append(("user", "\n".join(run)))
            continue
        text = _message_text(m)
        if tool_turn and m.role == "assistant" and m.tool_calls:
            text = render_assistant_turn(text, m.tool_calls)
        pairs.append((m.role, text))
        i += 1
    return pairs


def render_pairs(
    model: Model | MLXEngine, pairs: list[tuple[str, str]], *, thinking: bool = False
) -> str:
    """Apply the model's chat template to prepared `(role, text)` pairs.

    Shared with the Anthropic surface (server/anthropic_api.py), which prepares its own
    pairs but must not reimplement templating or the error mapping.
    """
    try:
        if thinking:
            return model.apply_chat_template(pairs, True, enable_thinking=True)
        return model.apply_chat_template(pairs, True)
    except (RuntimeError, ValueError) as exc:
        # No template, or one llama.cpp cannot apply. That is a request-level problem the
        # caller can act on (send a raw prompt / use another model), not a 500.
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _render_prompt(
    model: Model | MLXEngine, req: ChatCompletionRequest, *, thinking: bool = False
) -> str:
    """Render a ChatCompletionRequest to the raw prompt string for the engine."""
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages must not be empty")
    if getattr(model, "native_chat", False):
        messages = [native_message("system" if m.role == "developer" else m.role, _message_text(m),
                                   m.tool_calls, m.tool_call_id) for m in req.messages]
        try:
            return render_native(model, messages, req.tools, req.tool_choice, thinking=thinking)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    pairs = _message_pairs(req)
    if req.tools:
        # Tools cannot be handed to llama_chat_apply_template (no argument for them, and
        # it pattern-matches templates instead of running jinja), so they go into the
        # system message text before templating. See server/tools.py.
        pairs = inject_tools(pairs, req.tools, req.tool_choice)
    return render_pairs(model, pairs, thinking=thinking)


# Public alias -- backlog asks to settle on one name; keep both so callers
# and tests can use either spelling without churn.
render_prompt = _render_prompt


def _tool_history(req: ChatCompletionRequest) -> History:
    history = History()
    for m in req.messages:
        if m.role == "assistant":
            history.latest = []
            for call in m.tool_calls or ():
                fn = call.get("function")
                if isinstance(fn, dict):
                    history.add_call(call.get("id"), fn.get("name"), fn.get("arguments"))
        elif m.role == "tool":
            history.add_result(m.tool_call_id, _message_text(m))
    return history


def _request_params(
    req: ChatCompletionRequest, defaults: dict[str, object] | None = None
) -> RequestParams:
    # Shared builder so a new sampling field cannot be added to one surface and
    # forgotten on the other (see server/params.py).
    #
    # `defaults` is an exposed profile's sampling bundle. It fills only fields
    # the REQUEST left unset: a profile is a default, not an override, so
    # `temperature=0` sent explicitly still beats a profile that prefers 0.7.
    #
    # The store normalises a bundle on every write, but profiles.json can be
    # hand-edited, and a value the request schema would refuse must fail the
    # request the way a bad request field does -- a 400 naming the field --
    # not as a ValueError here or a TypeError inside engine admission.
    try:
        d = normalise_sampling(defaults or {})
    except ProfileError as exc:
        raise HTTPException(
            status_code=400, detail=f"exposed profile: {exc}"
        ) from exc

    def pick(field: str, value: object) -> object:
        return d.get(field) if value is None else value

    stops = normalize_stops(req.stop)
    if not stops and d.get("stop"):
        stops = normalize_stops(d["stop"])
    max_tokens = req.resolved_max_tokens(DEFAULT_MAX_TOKENS)
    # The cap has two spellings and the profile may fill it only when NEITHER
    # was sent. Testing the legacy field alone let a profile's cap beat an
    # explicit `max_completion_tokens` -- the spelling `resolved_max_tokens`
    # says wins lost to a default.
    if (req.max_tokens is None and req.max_completion_tokens is None
            and d.get("max_tokens")):
        max_tokens = d["max_tokens"]
    return build_params(
        max_tokens=max_tokens,
        # `stop` may be a bare string or a list of them; the engine takes the normalised
        # tuple so it can stop decoding past the delimiter instead of merely having its
        # output truncated here.
        stop=stops,
        temperature=pick("temperature", req.temperature),
        top_p=pick("top_p", req.top_p),
        top_k=pick("top_k", req.top_k),
        seed=pick("seed", req.seed),
    )


def _parsing_names(req: ChatCompletionRequest) -> set[str] | None:
    """Tool names to accept in the output, or None meaning "do not parse at all".

    Not parsing when no tools were offered is deliberate: a request without `tools` must
    behave exactly as it did before tool calling existed, even if the model spontaneously
    emits something that looks like a call. Same for `tool_choice="none"` -- the client
    said it will not dispatch calls, so `<tool_call>` text is just text.

    Follow-up contract (intentional asymmetry with `_message_pairs`): history still
    renders as `<tool_call>` / `<tool_response>` when `tools` is omitted but prior
    turns carry `tool_calls` / `tool` roles, so the model sees the trained shape;
    however new output is NOT parsed into calls unless `tools` is declared this turn.
    Parsing a call the client never offered would hand it a dispatch it cannot honor.

    `None` is the parser's own spelling of "off" (see tools.ToolCallStreamParser), so it
    is handed over as-is rather than branched on here; the Anthropic surface derives the
    same value the same way in `anthropic_api._parsing_names`.
    """
    if not req.tools:
        return None
    mode, _ = resolve_tool_choice(req.tool_choice)
    if mode == "none":
        return None
    return tool_names(req.tools)


def _tool_call(call: ParsedToolCall) -> ToolCall:
    return ToolCall(
        id=call.id, function=FunctionCall(name=call.name, arguments=call.arguments)
    )


def _tool_call_delta(call: ParsedToolCall) -> ToolCallDelta:
    """One delta carrying a whole call.

    OpenAI may spread a call over several deltas (id/name first, then argument
    fragments); sending it in one is a valid degenerate case of the same protocol -- a
    client accumulating by `index` gets the identical result -- and it avoids emitting
    argument fragments before the JSON is known to be well-formed, which is what would
    force a client to handle a call we later decide was malformed.
    """
    return ToolCallDelta(
        index=call.index,
        id=call.id,
        function=FunctionCallDelta(name=call.name, arguments=call.arguments),
    )


def speculation_summary(engine: Any) -> dict[str, Any] | None:
    """What speculation is doing on this engine, for /health.

    None for an engine without the counters. The gate block says whether
    drafts are currently paying and what each mode measures, which is the
    only way to tell "speculation is on but the gate has it parked" from
    "speculation is off" without reading engine internals.
    """
    if not hasattr(engine, "spec_drafted"):
        return None
    out: dict[str, Any] = {
        "drafted": engine.spec_drafted,
        "accepted": engine.spec_accepted,
        "acceptance_rate": engine.spec_acceptance_rate,
        "recomputes": getattr(engine, "spec_recomputes", 0),
        "fallbacks": getattr(engine, "spec_fallbacks", 0),
    }
    gate = getattr(engine, "spec_gate", None)
    if gate is not None:
        out["gate"] = {
            "drafting": gate.drafting,
            "draft_tps": gate.draft_tps,
            "plain_tps": gate.plain_tps,
            "probes": gate.probes,
        }
    return out


def build_app(
    model: Model | None,
    config: EngineConfig | None = None,
    *,
    served_model_name: str | None = None,
    draft_model: Model | None = None,
    mlx_model_path: str | None = None,
    model_dir: str | None = None,
    preload: str | None = None,
    api_key: str | None = None,
) -> FastAPI:
    config = config or EngineConfig()
    # Pool mode: `model_dir` replaces the single model/mlx_model_path pair.
    # Engines load lazily per request, so startup does not pay for weights
    # nobody has asked for yet (see engine/pool.py).
    pool = None
    if model_dir is not None:
        if model is not None or mlx_model_path is not None:
            raise ValueError(
                "model_dir is mutually exclusive with model/mlx_model_path"
            )
        from ..engine.pool import ModelPool

        pool = ModelPool(model_dir, config)
    # Profiles live beside the models they describe, so the store is anchored
    # to the model directory. Without one there is nowhere to persist them and
    # the surfaces report themselves empty rather than inventing a location.
    profile_store = ProfileStore(model_dir) if model_dir is not None else None
    # Downloads land in the model directory and rescan the pool on success,
    # so a finished download is servable without a restart. The Hub index is
    # separate because browsing works with no model directory at all.
    downloads = (
        DownloadManager(model_dir, pool=pool) if model_dir is not None else None
    )
    hub = HubIndex()
    # A second manager, same machinery, different fetcher. Both write into
    # the same model directory and rescan the same pool.
    ms_downloads = (
        DownloadManager(model_dir, pool=pool, fetcher=MSFetcher())
        if model_dir is not None else None
    )
    ms_index = ModelScopeIndex()
    # A plan's probes belong to one checkpoint; over a pool only "on" makes sense, where
    # each model gets the plan bundled for it or none (engine/pool.py, safety_gap).
    if config.safety_config and (
        (pool is None and config.engine != "mlx")
        or (pool is not None and config.safety_config != "on")
    ):
        raise ValueError("safety_config needs engine='mlx' and a single model, or 'on' over a model directory")
    if pool is None and config.engine not in ("metal", "mlx"):
        raise ValueError(
            f"engine must be 'metal' or 'mlx'; got {config.engine!r}"
        )
    if pool is not None:
        engine = None
        async_engine = None
        renderer = None
        ids = [m["id"] for m in pool.list()]
        model_name = served_model_name or (ids[0] if ids else "none")
    elif config.engine == "mlx":
        if draft_model is not None:
            raise ValueError("draft_model is a Metal-backend option; unset it with engine='mlx'")
        if mlx_model_path is None:
            raise ValueError("engine='mlx' needs mlx_model_path (directory of MLX weights)")
        from ..engine.mlx_engine import MLXEngine

        engine = MLXEngine(mlx_model_path, config)
        model_name = served_model_name or mlx_model_path.rstrip("/").rsplit("/", 1)[-1] or "local"
    else:
        if model is None:
            raise ValueError("engine='metal' needs a loaded Model")
        engine = MetalEngine(model, config, draft_model=draft_model)
        model_name = served_model_name or model.meta_val("general.name") or "local"
    if pool is None:
        # Prompt rendering + token counting go through whichever object owns a
        # tokenizer: the llama Model, or the MLXEngine itself (same two methods).
        renderer = model if model is not None else engine
        async_engine = AsyncEngine(engine)

    async def resolve(requested: str | None):
        """(model_id, engine, renderer, overlay) for one request.

        Constant in single-model mode; in pool mode this is where a load can
        happen, so it is awaited inside the handler rather than captured at
        registration.

        `overlay` carries the sampling defaults of an exposed profile. An id
        like `my-model:precise` names one model to load and one settings
        bundle to apply, so the split happens HERE -- ahead of the pool,
        which knows nothing about profiles and would reject the id outright.
        """
        overlay: dict[str, object] = {}
        if profile_store is not None and requested:
            requested, overlay = profile_store.resolve_overlay(requested)
        if pool is None:
            return model_name, async_engine, renderer, overlay
        try:
            mid, eng = await pool.acquire(requested)
        except ModelPoolBusy as exc:
            # The pool is being rewritten (a context benchmark is reloading
            # models at probe sizes). Nothing about the request is wrong and
            # the condition is temporary, which is what 503 says; a 400 here
            # would tell the client to fix a request that is fine.
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        raw = pool.engine_for(mid)
        # MetalEngine delegates tokenization to its Model; MLXEngine owns it.
        return mid, eng, (getattr(raw, "model", None) or raw), overlay

    # The pool only waits for a model's live requests before unloading it if
    # the request paths TELL it they are live. Every handler below brackets
    # its work with these two, from right after `resolve` (no await in
    # between, so an eviction cannot slip into the gap) until the response is
    # complete -- on the streaming paths that is the generator's finally, not
    # the handler's return. Without the bracket `in_flight` stayed 0 forever,
    # and an eviction, an admin unload or a context benchmark stopped the
    # engine under a running request, which then ended as a truncated 200.
    def request_started(model_id: str) -> None:
        if pool is not None:
            pool.request_started(model_id)

    def request_finished(model_id: str) -> None:
        if pool is not None:
            pool.request_finished(model_id)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # The engine thread starts here rather than in build_app so it is bound to the
        # loop that will actually serve requests.
        if async_engine is not None:
            await async_engine.start()
        if preload and pool is not None:
            # Pool mode loads lazily, so the FIRST request pays the whole
            # 15-19 GiB weight load. Preloading moves that cost to startup,
            # which is what a desktop app wants: the server reports healthy
            # only once it can actually answer quickly.
            #
            # A failure here must NOT abort startup -- a bad --preload name
            # or a model too large for the host would otherwise leave the
            # user with no server at all rather than a working one missing a
            # warm model.
            target = preload
            if preload == "first":
                # NOT None: resolve(None) only succeeds when the pool holds
                # exactly one model, so passing None here failed with
                # "unknown model None" on any real multi-model directory.
                listed = pool.list()
                target = listed[0]["id"] if listed else None
            try:
                if target is None:
                    raise ValueError(f"no models found under {model_dir}")
                mid, _engine = await pool.acquire(target)
                logger.info("preloaded %s", mid)
            except Exception as exc:  # noqa: BLE001 - reported; must not kill the server
                logger.warning("preload of %r failed: %s", preload, exc)
        try:
            yield
        finally:
            # Before the pool goes: a run left pending at loop close never
            # runs its own cleanup, which would leave the pool in
            # maintenance with a probe engine resident. Waiting here is what
            # makes that cleanup happen.
            runner = getattr(app.state, "ctxbench", None)
            if runner is not None:
                await runner.shutdown()
            if pool is not None:
                await pool.stop_all()
            if async_engine is not None:
                await async_engine.stop()

    app = FastAPI(title="BigRabbit for Mac", lifespan=lifespan)
    # None leaves the server open, as it always was. With a key, everything but the
    # health probe and the sign-in page needs it (server/auth.py).
    app.state.auth = None
    if api_key:
        from .auth import ApiKeyAuth

        app.add_middleware(ApiKeyAuth, key=api_key)
        app.state.auth = ApiKeyAuth(None, api_key)
    app.state.engine = async_engine
    safety = SafetySurface(engine, pool=pool, requested=config.safety_config, model_name=model_name)
    app.add_exception_handler(SafetyStopped, safety_stopped_response)  # type: ignore[arg-type]
    app.include_router(safety.router())
    app.state.pool = pool
    app.state.resolve = resolve
    # Counters behind /admin/api/stats. Created here rather than in the webui
    # module because the request paths below are what can observe a request
    # finishing; the dashboard only reads what they record.
    stats = ServerStats()
    app.state.stats = stats
    app.state.profiles = profile_store
    app.state.downloads = downloads
    # The runner drives `resolve`, so a benchmark loads the model the same
    # way a request does -- including the pool's LRU accounting -- and it
    # gets the same in-flight bracket, so an eviction waits for a row to
    # drain instead of stopping the engine under it.
    bench = (
        BenchRunner(
            resolve,
            request_started=request_started,
            request_finished=request_finished,
        )
        if model_dir is not None else None
    )
    app.state.bench = bench
    # Takes the POOL, not `resolve`: it reloads the model at each candidate
    # context size, which is residency work rather than request work. Pool
    # mode only -- there is no single-model equivalent of "load this one
    # again at a different n_ctx" that would not restart the process.
    ctxbench = ContextBenchRunner(pool) if pool is not None else None
    app.state.ctxbench = ctxbench

    # Web UI at /admin (derived from oMLX, Apache-2.0 -- see
    # bigrabbit/server/webui/__init__.py for provenance and changes). Optional: a
    # trimmed install without jinja2 still serves the API.
    try:
        from .webui.routes import mount as _mount_webui

        _mount_webui(app, engine, model_name, pool, stats=stats,
                     profiles=profile_store, downloads=downloads, hub=hub,
                     bench=bench, ms_downloads=ms_downloads, ms_index=ms_index,
                     ctxbench=ctxbench)
        app.state.webui = True
    except ImportError:  # noqa: BLE001 - jinja2/static deps absent; API still serves
        app.state.webui = False

    @app.get("/health")
    async def health() -> dict[str, object]:
        if pool is not None:
            # Read-only: never triggers a load, so /health stays cheap even
            # when nothing is resident.
            return {
                "status": "ok",
                "mode": "pool",
                "models": len(pool.list()),
                "loaded": pool.loaded_ids,
                "resident_bytes": pool.resident_bytes,
                "budget_bytes": pool.budget_bytes,
            }
        body: dict[str, object] = {
            "status": "ok",
            "model": model_name,
            "n_ctx": engine.ctx.n_ctx,
            "n_ctx_seq": engine.ctx.n_ctx_seq,
            "n_seq_max": engine.ctx.n_seq_max,
            "free_seq_slots": engine.n_free_seq_slots,
            "decode_calls": engine.ctx.decode_calls,
        }
        hotlist = getattr(engine, "_hotlist", None)
        if hotlist is not None:
            body["hotlist"] = {
                "hits": hotlist.hits,
                "misses": hotlist.misses,
                "hit_rate": hotlist.hit_rate(),
            }
        spec = speculation_summary(engine)
        if spec is not None:
            body["speculation"] = spec
        if safety.monitor is not None:
            body["safety"] = safety.monitor.summary()
        return body

    @app.get("/v1/models")
    async def list_models() -> ModelList:
        ids = [m["id"] for m in pool.list()] if pool is not None else [model_name]
        # An exposed profile IS a model id as far as a client is concerned --
        # listing it is what lets one be picked from a model dropdown rather
        # than typed from memory.
        if profile_store is not None:
            ids += [eid for eid, _base, _p in profile_store.exposed()]
        return ModelList(data=[ModelCard(id=i) for i in ids])

    async def admit(
        req: ChatCompletionRequest, http_request: Request, response_id: str,
        *, raw_prompt: str | None = None,
    ) -> Admitted:
        """Resolve, render, review and submit one request; the pool bracket is open on
        return and closed here on any failure. `raw_prompt` skips the chat template."""
        try:
            served, engine_r, renderer_r, overlay = await resolve(req.model)
        except ModelPoolError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        request_started(served)
        turn: SafetyTurn | None = None
        try:
            # Only a renderer that runs the model's own template can switch thinking on;
            # llama.cpp's pattern matcher has no such argument, so there it stays off.
            thinking = (
                raw_prompt is None
                and wants_reasoning(req.reasoning_effort, req.chat_template_kwargs)
                and getattr(renderer_r, "supports_thinking", False)
            )
            text = raw_prompt
            if text is None:
                text = _render_prompt(renderer_r, req, thinking=thinking)
            # The profile supplies DEFAULTS: an explicit value on the request
            # always wins, because a client that asked for temperature=0 means it
            # even when the profile it selected prefers 0.7.
            params = _request_params(req, defaults=overlay)
            known_tools = _parsing_names(req)
            # Read BEFORE submitting: the delta across the request is how many
            # prompt tokens the prefix cache served. Under concurrency a token
            # can land on a neighbouring request's tally, but the SUM -- which is
            # all /admin/api/stats reports -- stays exact.
            cached_before = _prefix_tokens(engine_r)
            prompt, turn = safety.begin(
                renderer_r, text, params, history=_tool_history(req), known=known_tools,
                response_id=response_id, http_request=http_request,
                chat=raw_prompt is None, reasoning=thinking, engine=engine_r,
            )
            n_prompt = len(prompt) if isinstance(prompt, list) else count_tokens(renderer_r, prompt)
            t_submit = time.perf_counter()
            request_id = await submit_request(engine_r, prompt, params)
        except BaseException:  # noqa: BLE001 - re-raised; the bracket and a claimed replay must close
            if turn is not None:
                turn.finish()
            request_finished(served)
            raise
        return Admitted(
            engine=engine_r, request_id=request_id, served=served, prompt=text,
            params=params, known_tools=known_tools, thinking=thinking, n_prompt=n_prompt,
            cached_before=cached_before, t_submit=t_submit, turn=turn,
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest, http_request: Request):
        if req.n is not None and req.n != 1:
            raise HTTPException(status_code=400, detail="only n=1 is supported")
        # Before anything is rendered or admitted: a non-positive cap is unsatisfiable,
        # and the engine's `n_generated >= max_tokens` would read it as "retire after
        # one token" and answer with a plausible-looking 200. Same check, same 400, as
        # /v1/messages -- see schemas.max_tokens_error for why it is here and not on the
        # model.
        cap_error = req.cap_error()
        if cap_error is not None:
            raise HTTPException(status_code=400, detail=cap_error)

        completion_id = _rid("chatcmpl")
        adm = await admit(req, http_request, completion_id)
        served, engine_r, request_id = adm.served, adm.engine, adm.request_id
        params, known_tools, turn = adm.params, adm.known_tools, adm.turn
        n_prompt, cached_before, t_submit = adm.n_prompt, adm.cached_before, adm.t_submit
        streaming = False
        try:
            if req.stream:
                # From here the generator owns the bracket: its finally
                # is the only place that knows when the stream is done.
                streaming = True
                return sse_response(
                    _sse(
                        engine_r,
                        request_id,
                        served,
                        http_request,
                        known_tools,
                        params.stop,
                        stats=stats,
                        n_prompt=n_prompt,
                        t_submit=t_submit,
                        cached_before=cached_before,
                        served=served,
                        on_finished=lambda: request_finished(served),
                        turn=turn,
                        thinking=adm.thinking,
                        prompt=adm.prompt,
                        include_usage=bool(req.stream_options and req.stream_options.include_usage),
                    ),
                )

            # The same filter object the SSE path runs, fed the same pieces in the same
            # order, so the assembled body cannot drift from the streamed text -- the reason
            # `parse_tool_calls` is the streaming parser fed one chunk, applied to the other
            # thing that now withholds text. With no `stop` it is a pass-through, so this
            # path is byte-identical to what it produced before.
            stopper = StopSequenceFilter(params.stop)
            completed = False
            try:
                parts: list[str] = []
                n_completion = 0
                finish_reason = "stop"
                t_first: float | None = None
                async for out in turn.stream(engine_r, request_id):
                    if t_first is None:
                        t_first = time.perf_counter()
                    if await http_request.is_disconnected():
                        await engine_r.cancel(request_id)
                        break
                    # The engine's natural-end retirement (eog) does not append
                    # to output_tokens / n_generated, so counting it would make
                    # `completion_tokens` off by one (10 vs 9) -- see
                    # `counts_as_token` for why its piece does not decide this.
                    if counts_as_token(out):
                        n_completion += 1
                    emittable, hit = stopper.push(out.piece)
                    parts.append(emittable)
                    if hit:
                        # Stop consuming: the engine retires on this same token, and on a
                        # stream that does not (a replayed one) `release` cancels it. The
                        # reason goes through the same table as the engine's own, so the
                        # two cannot name this condition differently.
                        finish_reason = _openai_finish_reason("stop_sequence")
                        completed = True
                        break
                    if out.finished:
                        completed = True
                        finish_reason = _openai_finish_reason(out.finish_reason)
                else:
                    parts.append(stopper.flush())
            finally:
                engine_r.release(request_id)
                _record(
                    stats, engine_r,
                    n_prompt=n_prompt, n_completion=n_completion,
                    cached_before=cached_before,
                    t_submit=t_submit, t_first=t_first, model=served,
                    outcome=outcome_of(completed),
                )

            reasoning, text = split_reasoning("".join(parts), adm.thinking, adm.prompt)
            content: str | None = text
            tool_calls: list[ToolCall] | None = None
            try:
                # `known_tools is None` means parsing is off, which the parser implements as a
                # pass-through (content == text, no calls) -- so the pre-tools response shape
                # is preserved without a second guard restating what "off" means here.
                parsed = parse_tool_calls(text, known_tools)
            except Exception:  # noqa: BLE001 - a parse failure must degrade, not 500
                # Nothing in the parser is supposed to raise, but the whole server is one
                # process: falling back to the raw text costs a tool call, whereas a 500
                # here would also mean the engine slot was burned for nothing.
                parsed = None
            if parsed is not None:
                content = parsed.content
                if parsed.tool_calls:
                    tool_calls = [_tool_call(c) for c in parsed.tool_calls]
                    for c in parsed.tool_calls:
                        turn.issue(c.id, c.name)
                    # The engine's reasons are eog/length/context/cancelled; "tool_calls"
                    # exists only at the protocol boundary, so it is set here.
                    finish_reason = "tool_calls"
            turn.finish()
            return ChatCompletion(
                id=completion_id,
                # the model actually served, which in pool mode is not the
                # startup default
                model=served,
                choices=[
                    Choice(
                        message=ResponseMessage(
                            content=content, tool_calls=tool_calls,
                            reasoning_content=reasoning or None,
                        ),
                        finish_reason=finish_reason,
                    )
                ],
                usage=Usage(
                    prompt_tokens=n_prompt,
                    completion_tokens=n_completion,
                    total_tokens=n_prompt + n_completion,
                ),
            )
        finally:
            if not streaming:
                request_finished(served)
                turn.finish()

    # --- Anthropic Messages surface -------------------------------------------------
    # Mounted on the same app so one server serves both protocols against one loaded
    # model. `render_pairs` is passed in rather than reimplemented: prompt construction
    # is the one thing the two surfaces must never disagree about.
    anthropic_router = APIRouter()
    register_anthropic_routes(
        anthropic_router,
        model=renderer,
        async_engine=async_engine,
        model_name=model_name,
        resolve=resolve,
        render_prompt=render_pairs,
        request_started=request_started,
        request_finished=request_finished,
        # The same counters, through the same helpers, as the OpenAI route.
        record=lambda engine, **counts: _record(stats, engine, **counts),
        prefix_tokens=_prefix_tokens,
        # One defaults-merge for an exposed profile's sampling bundle, so the
        # two surfaces cannot disagree about what "default, not override" means.
        request_params=_request_params,
        safety=safety,
    )
    app.include_router(anthropic_router)

    def record(engine: object, **counts: Any) -> None:
        _record(stats, engine, **counts)

    for register in (register_responses_routes, register_completions_routes):
        register(app, admit=admit, record=record, request_finished=request_finished)

    @app.get("/v1/stats")
    async def runtime_stats() -> dict[str, Any]:
        return runtime_report(
            stats, engine=engine, model_name=model_name, pool=pool, config=config)

    return app


def _prefix_tokens(engine: object) -> int:
    """Prompt tokens the prefix cache has served, or 0 where there is no cache.

    The two backends spell the counter differently: MLXEngine keeps
    `prefix_hit_tokens`, MetalEngine `prefix_cache_tokens_saved` (the name
    its own tests assert on, so it is read here rather than renamed). Either
    may be absent -- a backend without a cache, or one with it switched off --
    and that degrades to 0 rather than raising: stats are observability,
    never a reason to fail a completion.
    """
    raw = getattr(engine, "engine", engine)
    value = getattr(raw, "prefix_hit_tokens", None)
    if value is None:
        value = getattr(raw, "prefix_cache_tokens_saved", 0)
    return int(value or 0)


def _record(
    stats: ServerStats,
    engine: object,
    *,
    n_prompt: int,
    n_completion: int,
    cached_before: int,
    t_submit: float,
    t_first: float | None,
    model: str | None = None,
    outcome: str = "successful",
) -> None:
    """Fold a finished request into the counters. Swallows everything.

    Called from `finally` blocks on both completion paths, including the
    cancelled and errored ones -- a request that burned a slot is a request
    that happened. Anything raised here would replace the client's real
    result (or real error) with an accounting bug, so nothing may escape.
    """
    try:
        now = time.perf_counter()
        cached = max(0, _prefix_tokens(engine) - cached_before)
        stats.record(
            prompt_tokens=n_prompt,
            completion_tokens=n_completion,
            cached_tokens=cached,
            prefill_seconds=(t_first - t_submit) if t_first else None,
            decode_seconds=(now - t_first) if t_first else None,
            model=model,
            outcome=outcome,
            ttft=(t_first - t_submit) if t_first else None,
            elapsed=now - t_submit,
        )
    except Exception:  # noqa: BLE001 - counters must never break a response
        pass


async def _sse(
    engine: AsyncEngine,
    request_id: int,
    model_name: str,
    http_request: Request,
    known_tools: set[str] | None = None,
    stops: tuple[str, ...] = (),
    *,
    stats: ServerStats | None = None,
    n_prompt: int = 0,
    t_submit: float = 0.0,
    cached_before: int = 0,
    served: str | None = None,
    on_finished: Callable[[], None] | None = None,
    turn: SafetyTurn | None = None,
    thinking: bool = False,
    prompt: str = "",
    include_usage: bool = False,
) -> AsyncIterator[bytes]:
    """Emit OpenAI-shaped SSE frames, then `[DONE]`.

    `include_usage` adds OpenAI's last chunk, with the token counts and no choices.

    `on_finished` runs in the finally, after the engine slot is released: it
    is how the handler's in-flight bracket on the pool closes for a stream,
    whose handler returned long before the last token.
    """
    completion_id = turn.response_id if turn is not None else _rid("chatcmpl")
    # Two things now withhold text on this one stream, and the order is load-bearing:
    # the stop filter runs FIRST, upstream of the tool parser. A stop sequence is
    # defined over the model's raw output -- that is what the engine scans to stop
    # decoding -- so scanning anything else here could disagree with the engine about
    # where the turn ended. Feeding the parser only post-filter text also means it never
    # sees a byte the client must not receive, so nothing ever has to be un-sent; each
    # stage withholds only its own trailing partial, and the composition is a plain
    # pipeline of prefix-preserving filters.
    stopper = StopSequenceFilter(stops)
    # Same state machine the non-streaming path runs, so the assembled deltas cannot
    # drift from the whole-response body. `known_tools is None` means tool parsing is off
    # for this request, and the parser answers that by passing every chunk through
    # untouched -- so this path needs no "no parser" variant of itself.
    parser = ToolCallStreamParser(known_tools)
    # Between the two: a call the model only thinks about is not a call.
    splitter = ReasoningSplitter(thinking, prompt)

    def frame(choice: ChunkChoice) -> bytes:
        chunk = ChatCompletionChunk(id=completion_id, model=model_name, choices=[choice])
        # exclude_none matches OpenAI's wire shape: an absent delta field is omitted, not
        # sent as null. Emitting {"content": null} makes the common client idiom
        # `delta.get("content", "")` yield None and blow up on concatenation.
        # finish_reason is re-added explicitly below because OpenAI *does* send it as
        # null on every non-final chunk, and some clients switch on its presence.
        payload = chunk.model_dump(exclude_none=True)
        if include_usage:
            payload["usage"] = None
        for ch in payload["choices"]:
            ch.setdefault("finish_reason", None)
            ch.setdefault("delta", {})
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()

    def tool_frames(piece: str, *, final: bool) -> list[bytes]:
        """Run `piece` through the parser and turn its output into frames.

        Text may lag the tokens here: a chunk that could still turn out to be the start
        of `<tool_call>` is withheld until it is decided, which is the only way a call
        split across token pieces can be recognised at all. With parsing off nothing is
        withheld, so each piece becomes exactly one content frame.
        """
        reasoning, piece = splitter.push(piece)
        if final:
            more, tail = splitter.flush()
            reasoning, piece = reasoning + more, piece + tail
        try:
            text, calls = parser.push(piece)
            if final:
                tail, _ = parser.flush()
                text += tail
        except Exception:  # noqa: BLE001 - degrade to raw text rather than tearing down
            # See the non-streaming path: degrade to raw text rather than tearing down
            # the response (or the process) over a parse.
            text, calls = piece, []
        out: list[bytes] = []
        if reasoning:
            out.append(frame(ChunkChoice(delta=Delta(reasoning_content=reasoning))))
        if text:
            out.append(frame(ChunkChoice(delta=Delta(content=text))))
        for call in calls:
            if turn is not None:
                turn.issue(call.id, call.name)
            out.append(
                frame(ChunkChoice(delta=Delta(tool_calls=[_tool_call_delta(call)])))
            )
        return out

    n_completion = 0
    completed = False
    t_first: float | None = None
    try:
        # First frame announces the role and carries no content, as OpenAI does.
        yield frame(ChunkChoice(delta=Delta(role="assistant")))
        source = engine.stream(request_id) if turn is None else turn.stream(engine, request_id)
        async for out in source:
            if t_first is None:
                t_first = time.perf_counter()
            # Same rule as the non-streaming path: the natural-end retirement
            # is not a generated token, whatever piece it flushed.
            if counts_as_token(out):
                n_completion += 1
            # A client that hangs up mid-stream should stop costing us decodes.
            if await http_request.is_disconnected():
                await engine.cancel(request_id)
                return
            text, hit = stopper.push(out.piece)
            final = hit or out.finished
            if final and not hit:
                # Generation ended without the delimiter: release whatever the filter
                # was holding back for a match that never completed.
                text += stopper.flush()
            if text or final:
                for f in tool_frames(text, final=final):
                    yield f
            if final:
                completed = True
                reason = _openai_finish_reason(
                    "stop_sequence" if hit else out.finish_reason
                )
                if parser.n_calls:
                    reason = "tool_calls"
                yield frame(ChunkChoice(delta=Delta(), finish_reason=reason))
            if hit:
                break  # `release` in the finally cancels whatever is still in flight
        if include_usage and completed:
            last = ChatCompletionChunk(id=completion_id, model=model_name, choices=[])
            payload = {**last.model_dump(), "usage": usage_payload(n_prompt, n_completion)}
            yield f"data: {json.dumps(payload)}\n\n".encode()
        yield b"data: [DONE]\n\n"
    except SafetyStopped as exc:
        # The 200 is long gone; an `error` object is how OpenAI's clients learn of a
        # failure mid-stream.
        yield f"data: {json.dumps({'error': exc.body})}\n\n".encode()
        yield b"data: [DONE]\n\n"
    finally:
        engine.release(request_id)
        if turn is not None:
            turn.finish()
        if stats is not None:
            _record(
                stats, engine,
                n_prompt=n_prompt, n_completion=n_completion,
                cached_before=cached_before,
                t_submit=t_submit, t_first=t_first, model=served,
                outcome=outcome_of(completed),
            )
        if on_finished is not None:
            on_finished()
