"""Thin argv dispatcher.

Mirrors BigRabbit for Mac's ``cli.py`` shape (parse a subcommand, lazily import the module that
implements it) so the Phase 2 control-plane port can slot ``serve``/``shell``/``ctl`` in
next to these without restructuring. Phase 0 ships only ``generate`` and ``info``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time


def _add_model_args(p: argparse.ArgumentParser, required: bool = True) -> None:
    p.add_argument("--model", "-m", required=required, help="model weights: a .gguf file for --engine metal, a directory for --engine mlx")
    p.add_argument("--n-gpu-layers", type=int, default=-1,
                   help="layers on the Metal backend (-1 = all, the unified-memory default)")
    p.add_argument("--ctx-size", "-c", type=int, default=4096,
                   help="context length (default 4096; with --model-dir and no value, "
                        "each MLX model gets up to 32768)")
    p.add_argument("--no-flash-attn", action="store_true", help="disable flash attention")


def _add_adapt_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-adapt", action="store_true",
                   help="disable host memory-fit adaptation of --ctx-size "
                        "(see br host)")


def _ctx_explicit(argv: list[str]) -> bool:
    """Was --ctx-size/-c passed on this command line (explicit wins over adapt)?"""
    return any(t == "-c" or t == "--ctx-size" or t.startswith("--ctx-size=")
               for t in argv)


def _adapt_ctx_or_die(args, explicit_ctx: bool, prog: str) -> int | None:
    """Clamp args.ctx_size to host RAM. None = proceed, int = exit code."""
    if getattr(args, "no_adapt", False):
        return None
    if getattr(args, "model", None) is None:
        # Pool mode: there is no single model to size against. Each engine
        # adapts its own ctx when the pool loads it.
        return None
    from .host import HostFitError, adapt_ctx, model_bytes, probe

    size = model_bytes(args.model)
    if not size:
        return None  # missing weights: the load step reports that itself
    try:
        res = adapt_ctx(args.ctx_size, size, probe(), explicit=explicit_ctx)
    except HostFitError as exc:
        print(f"br {prog}: {exc}", file=sys.stderr)
        return 2
    args.ctx_size = res.n_ctx
    for note in res.notes:
        print(f"br {prog}: {note}", file=sys.stderr)
    return None


def _cmd_host(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="br host",
        description="Show detected Mac model/chip/GPU/RAM and the ctx fit "
                    "for a model (what --no-adapt disables).",
    )
    ap.add_argument("--model", "-m", default=None,
                    help="weights to check fit for (.gguf file or MLX dir)")
    ap.add_argument("--ctx-size", "-c", type=int, default=4096,
                    help="context length to check (default 4096)")
    args = ap.parse_args(argv)

    from .host import HostFitError, adapt_ctx, describe, model_bytes, probe

    caps = probe()
    print(describe(caps))
    if args.model is None:
        return 0
    size = model_bytes(args.model)
    print(f"model         : {args.model} ({size / 1024**3:.2f} GiB)")
    try:
        res = adapt_ctx(args.ctx_size, size, caps)
    except HostFitError as exc:
        print(f"fit           : NO — {exc}")
        return 2
    if res.n_ctx == args.ctx_size:
        print(f"fit           : yes at n_ctx {args.ctx_size}")
    else:
        print(f"fit           : n_ctx {args.ctx_size}->{res.n_ctx} recommended")
        for note in res.notes:
            print(f"                  {note}")
    return 0


def _cmd_info(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="br info", description="Print GGUF/model metadata.")
    _add_model_args(ap, required=True)
    args = ap.parse_args(argv)

    from . import Model, ModelParams

    mp = ModelParams()
    mp.n_gpu_layers = args.n_gpu_layers
    # Metadata only: simulate allocations instead of paying for the weights.
    mp.no_alloc = True
    model = Model(args.model, mp)

    print(f"desc          : {model.desc}")
    print(f"arch          : {model.meta_val('general.architecture')}")
    print(f"params        : {model.n_params / 1e9:.2f} B")
    print(f"size          : {model.size_bytes / 1024**3:.2f} GiB")
    print(f"n_layer       : {model.n_layer}")
    print(f"n_embd        : {model.n_embd}")
    print(f"n_vocab       : {model.n_vocab}")
    print(f"n_ctx_train   : {model.n_ctx_train}")
    for key in ("general.name", "general.quantization_version", "general.file_type"):
        val = model.meta_val(key)
        if val:
            print(f"{key:<14}: {val}")
    return 0


def _cmd_generate(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="br generate", description="Generate from a prompt.")
    _add_model_args(ap, required=True)
    ap.add_argument("--prompt", "-p", default="Explain what a mixture-of-experts model is, briefly.")
    ap.add_argument("--max-tokens", "-n", type=int, default=128)
    ap.add_argument("--temp", type=float, default=0.0, help="0 = greedy")
    _add_adapt_arg(ap)
    args = ap.parse_args(argv)

    rc = _adapt_ctx_or_die(args, _ctx_explicit(argv), "generate")
    if rc is not None:
        return rc

    from . import Context, ContextParams, Model, ModelParams, SamplerParams, generate

    mp = ModelParams()
    mp.n_gpu_layers = args.n_gpu_layers

    t0 = time.monotonic()
    model = Model(args.model, mp)
    t_load = time.monotonic() - t0

    cp = ContextParams()
    cp.n_ctx = args.ctx_size
    cp.flash_attn = not args.no_flash_attn

    sp = SamplerParams()
    sp.temp = args.temp

    ctx = Context(model, cp, sp)

    print(f"[loaded {model.desc} in {t_load:.2f}s]\n", file=sys.stderr)
    print(args.prompt, end="", flush=True)

    n_tok = 0
    t1 = time.monotonic()
    for piece in generate(model, ctx, args.prompt, max_tokens=args.max_tokens):
        print(piece, end="", flush=True)
        n_tok += 1
    elapsed = time.monotonic() - t1

    rate = n_tok / elapsed if elapsed > 0 else 0.0
    print(f"\n\n[{n_tok} tokens in {elapsed:.2f}s = {rate:.1f} tok/s]", file=sys.stderr)
    return 0


def _cmd_serve(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="br serve", description="Serve an OpenAI-compatible API over a GGUF model."
    )
    _add_model_args(ap, required=False)
    ap.add_argument("--recipe", default=None, metavar="PATH|qwen4",
                    help="ready-to-use recipe: path to JSON or shorthand 'qwen4' "
                         "(Qwen4-35B-A3B on MLX, 65 tok/s, prefix cache and batching on); "
                         "see models/recipes/")
    ap.add_argument("--receipt", default=None, metavar="PATH|qwen4",
                    help=argparse.SUPPRESS)  # deprecated alias for --recipe
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=1919)
    ap.add_argument("--n-batch", type=int, default=512)
    ap.add_argument("--n-ubatch", type=int, default=None,
                    help="micro-batch (default = n-batch; 512 is the tuned value for 30B MoE)")
    ap.add_argument("--n-seq-max", type=int, default=8,
                    help="max concurrent requests (each gets ctx-size/n-seq-max tokens "
                         "of KV unless --kv-unified)")
    ap.add_argument("--n-threads", type=int, default=0,
                    help="CPU threads (0 = auto; 10 is tuned for 30B MoE on M1 Max)")
    ap.add_argument("--n-threads-batch", type=int, default=0,
                    help="CPU threads for batch/prefill (0 = auto; keep 0, nonzero measured -7%%)")
    ap.add_argument("--speculative", action="store_true",
                    help="n-gram speculative decoding (greedy only; +5-7%% on repetitive text)")
    ap.add_argument("--spec-max-drafts", type=int, default=4,
                    help="max n-gram drafts per step (4 tuned; 8 collapses acceptance)")
    ap.add_argument("--model-dir", default=None, metavar="DIR",
                    help="serve every model under DIR (multi-model pool, lazy load + "
                         "LRU eviction; see engine/pool.py). Mutually exclusive with -m")
    ap.add_argument("--preload", default=None, metavar="MODEL",
                    help="load a model at startup instead of on first request "
                         "(pool mode only). Pass a model id, or 'first' for whichever "
                         "the pool lists first. Moves the 15-19 GiB weight load off the "
                         "first request; a failure is logged, not fatal")
    ap.add_argument("--mlx-batch", action="store_true",
                    help="continuous batching on the MLX backend: concurrent requests "
                         "decode in one batched step instead of one after another. "
                         "Aggregate throughput gain is small (~1.16x at 4 concurrent on "
                         "27B/M1 Max) but the last request sees its first token ~5x "
                         "sooner. Output-identical. Mutually exclusive with "
                         "--speculative / --mlx-mtp; composes with --mlx-prefix-cache; forces f16 KV "
                         "(mlx_kv_bits is ignored with a warning)")
    ap.add_argument("--concurrency-control", choices=("off", "aimd"), default="off",
                    help="with --mlx-batch: 'aimd' searches for the batch width that "
                         "decodes fastest, up to --n-seq-max, and queues the rest "
                         "(default off: batch everything that arrives)")
    ap.add_argument("--mlx-ngram-ssd", action="store_true",
                    help="Qwen4 on MLX: read the n-gram tables from the SSD as tokens "
                         "need them instead of loading them (10.7 GiB less memory on "
                         "Qwen4-35B-A3B, somewhat slower; same output)")
    ap.add_argument("--mlx-expert-ssd", type=int, default=0, metavar="N",
                    help="Qwen4 on MLX: keep N of each layer's experts in memory and "
                         "read the others from the SSD when a token needs them (0, the "
                         "default, loads all 256; 128 is 8.5 GiB less memory on "
                         "Qwen4-35B-A3B and much slower; same output)")
    ap.add_argument("--mlx-mtp", action="store_true",
                    help="MLX MTP-head speculation (needs an mtp.safetensors sidecar; "
                         "SPEC-mlx-mtp-draft.md). Output-identical but MEASURED SLOWER "
                         "than plain decode on mlx-lm 0.31.3 (11.4 AR vs 10.1 d1 / 8.7 "
                         "d3 on 27B/M1 Max): the trunk forward is linear in rows, so "
                         "verifying D+1 rows costs D+1 steps. Off by default.")
    ap.add_argument("--mlx-mtp-depth", type=int, default=0,
                    help="MTP draft depth (0 = the checkpoint's own mtp_depth_default, "
                         "clamped to mtp_depth_max)")
    ap.add_argument("--mlx-prefix-cache", action="store_true",
                    help="MLX exact-prefix prompt cache: repeat prompts skip prefill "
                         "(agent-loop TTFT; 2K 28s->~1s measured)")
    ap.add_argument("--mlx-prefix-cache-size", type=int, default=2,
                    help="max cached MLX prompt snapshots, LRU (default 2)")
    ap.add_argument("--api-key", default=None, metavar="KEY",
                    help="require this key on every request (Authorization: Bearer KEY or "
                         "x-api-key: KEY); the health probe stays open. Prefer BR_API_KEY in "
                         "the environment: an argument shows in `ps`. Falls back to auth.api_key "
                         "in ~/.bigrabbit/settings.json, which the Mac app writes. Default: no key")
    ap.add_argument("--safety", choices=("on", "off"), default=None,
                    help="review tool calls and replies with the probes bundled for "
                         "the model, or with --safety-config's (default off). With "
                         "--model-dir, models without bundled probes load unreviewed")
    ap.add_argument("--safety-config", default=None, metavar="PLAN|off",
                    help="monitor requests with the probes and policies of this plan "
                         "(MLX, single model; see SAFETY.md). Default: "
                         "$BR_SAFETY_CONFIG, else off")
    ap.add_argument("--kv-type", choices=("f16", "q8_0", "q4_0"), default="f16",
                    help="Metal KV cache type (llama.cpp type_k/type_v). q8_0 halves "
                         "KV bytes per token, q4_0 quarters them: a longer context in "
                         "the same RAM, measured for its decode cost in the recipe "
                         "notes. Needs flash attention")
    ap.add_argument("--kv-unified", action="store_true",
                    help="share one KV buffer across sequences; required for partial "
                         "prefix copies (see docs/llamacpp-notes.md)")
    ap.add_argument("--served-model-name", default=None,
                    help="name reported by /v1/models (defaults to the GGUF's own)")
    ap.add_argument("--draft-model", default=None, metavar="GGUF",
                    help="draft model for draft-model speculation (SPEC-draft-model.md); "
                         "its weights stay resident alongside the target's")
    ap.add_argument("--prefix-cache", action="store_true",
                    help="auto-pin repeated prompt prefixes to skip re-prefill "
                         "across requests (SPEC-prefix-cache.md)")
    ap.add_argument("--record-experts", action="store_true",
                    help="record MoE router distributions (SPEC-residency.md); single-seq only, profiling cost")
    ap.add_argument("--ssd-hotlist", action="store_true",
                    help="SSD hotlist LRU over routed experts (SPEC-ssd-hotlist.md, ds4-inspired); needs --record-experts")
    ap.add_argument("--ssd-hotlist-k", type=int, default=32,
                    help="resident experts per layer for hotlist (default 32)")
    ap.add_argument("--ssd-hotlist-bytes", default=None, metavar="BYTES",
                    help="byte budget alternative to --ssd-hotlist-k, e.g. 32GB or 1073741824 (ds4: --ssd-streaming-cache-experts)")
    ap.add_argument("--engine", default="mlx", choices=("metal", "mlx"),
                    help="inference backend (default mlx; 'metal' serves a GGUF via llama.cpp)")
    ap.add_argument("--log-level", default="info")
    _add_adapt_arg(ap)
    args = ap.parse_args(argv)

    # Explicitly-passed flags beat recipe values (fix: recipe used to
    # clobber them silently). Long opts map directly; shorts cover -m/-c.
    explicit: set[str] = set()
    for tok in argv:
        if tok.startswith("--"):
            explicit.add(tok[2:].replace("-", "_").split("=")[0])
        elif tok in ("-m", "-c"):
            explicit.add({"-m": "model", "-c": "ctx_size"}[tok])

    # --recipe shorthand: qwen4 -> models/recipes/qwen4.json (--receipt is a deprecated alias)
    recipe_arg = args.recipe if args.recipe is not None else args.receipt
    if recipe_arg is not None:
        import json
        import pathlib
        recipe_path = recipe_arg
        if recipe_path.lower() in ("qwen4", "qwen4-35b", "35b"):
            recipe_path = "models/recipes/qwen4.json"
        p = pathlib.Path(recipe_path)
        if not p.exists():
            print(f"br: recipe {recipe_arg!r} not found at {p}", file=sys.stderr)
            return 2
        data = json.loads(p.read_text())
        # Recipe keys with their argparse dests (n_ctx maps to ctx_size).
        # Unknown keys are rejected: silently dropping a perf-critical knob
        # (as happened with flash_attn) is worse than failing fast.
        known: dict[str, str] = {
            "model": "model", "engine": "engine", "ctx_size": "ctx_size",
            "n_ctx": "ctx_size", "n_batch": "n_batch", "n_ubatch": "n_ubatch",
            "n_seq_max": "n_seq_max", "n_threads": "n_threads",
            "n_threads_batch": "n_threads_batch", "kv_unified": "kv_unified",
            "kv_type": "kv_type",
            "flash_attn": "no_flash_attn",
            "speculative": "speculative", "spec_max_drafts": "spec_max_drafts",
            "prefix_cache": "prefix_cache",
            "prefix_cache_pins": "prefix_cache_pins",
            "prefix_cache_min_tokens": "prefix_cache_min_tokens",
            "mlx_prefix_cache": "mlx_prefix_cache",
            "mlx_prefix_cache_size": "mlx_prefix_cache_size",
            "mlx_kv_bits": "mlx_kv_bits",
            "mlx_mtp": "mlx_mtp", "mlx_mtp_depth": "mlx_mtp_depth",
            "mlx_batch": "mlx_batch", "preload": "preload",
            "safety_config": "safety_config",
            "mlx_concurrency": "concurrency_control",
            "mlx_ngram_ssd": "mlx_ngram_ssd",
            "mlx_expert_ssd": "mlx_expert_ssd",
            # Without this a nested layout like `<repo>/4-bit` would serve
            # under the name "4-bit", which is what clients would see in
            # /v1/models.
            "served_model_name": "served_model_name",
            "comment": "", "bench": "", "fallback_gguf": "",
            "fallback_engine": "", "mlx_fallback": "", "mlx_engine": "",
        }
        unknown = sorted(k for k in data if k not in known)
        if unknown:
            print(f"br: recipe {p} has unknown keys: {', '.join(unknown)}",
                  file=sys.stderr)
            return 2
        for k, dest in known.items():
            if not dest or k not in data or dest in explicit:
                continue
            if k == "flash_attn":
                # Inverted polarity: recipe true == flag absent.
                args.no_flash_attn = not data[k]
            else:
                setattr(args, dest, data[k])

    if args.safety_config is None:
        args.safety_config = os.environ.get("BR_SAFETY_CONFIG") or None
    if args.safety_config == "off" or args.safety == "off":
        args.safety_config = None
    if args.safety == "on" and args.safety_config is None:
        args.safety_config = "on"
    pooled = args.model_dir is not None
    if args.safety_config and (
        (pooled and args.safety_config != "on") or (not pooled and args.engine != "mlx")
    ):
        # A plan's probes belong to one checkpoint, and only the MLX engine can
        # read activations. Refused, not ignored: running unmonitored after
        # asking for monitoring is the one outcome nobody wants. Over a model
        # directory `--safety on` monitors the models that have bundled probes
        # and says which ones do not (GET /v1/safety/status).
        print("br serve: --safety-config needs --engine mlx and a single -m model; "
              "with --model-dir use --safety on", file=sys.stderr)
        return 2
    if args.safety_config == "on" and (
            problem := _no_safety_extra() if pooled else _no_bundled_safety(args.model)):
        print(f"br serve: {problem}", file=sys.stderr)
        return 2

    if args.model is not None and getattr(args, "model_dir", None) is not None:
        print("br serve: --model and --model-dir are mutually exclusive "
              "(one model, or a directory of them)", file=sys.stderr)
        return 2
    if args.model is None and getattr(args, "model_dir", None) is None:
        print("br serve: --model is required unless --recipe/--receipt or "
              "--model-dir is given", file=sys.stderr)
        return 2

    adapt_rc = _adapt_ctx_or_die(args, "ctx_size" in explicit, "serve")
    if adapt_rc is not None:
        return adapt_rc

    # Draft-model speculation and n-gram speculation are mutually exclusive
    # (MetalEngine refuses both). An explicitly passed --draft-model is the
    # rarer, deliberate choice, so it wins over recipe-enabled spec with a
    # warning; explicitly passing both is a genuine conflict and still errors.
    if args.draft_model and args.speculative:
        if "speculative" not in explicit:
            print("br: --draft-model disables recipe-enabled n-gram speculation",
                  file=sys.stderr)
            args.speculative = False

    try:
        from .server.launch import serve
    except ImportError as exc:  # fastapi/uvicorn are the [serve] extra, not a core dep
        print(
            f"br serve needs the server extras: pip install 'bigrabbit[serve]' ({exc})",
            file=sys.stderr,
        )
        return 1

    # Byte budget string -> int (ds4: "32GB" or "4000" slots; we support bytes)
    ssd_bytes = None
    if args.ssd_hotlist_bytes is not None:
        s = str(args.ssd_hotlist_bytes).strip().upper()
        mult = 1
        for suffix, factor in [("GB", 1<<30), ("G", 1<<30), ("MB", 1<<20), ("M", 1<<20), ("KB", 1<<10), ("K", 1<<10)]:
            if s.endswith(suffix):
                mult = factor
                s = s[:-len(suffix)]
                break
        try:
            ssd_bytes = int(float(s) * mult)
        except ValueError:
            print(f"br: invalid --ssd-hotlist-bytes {args.ssd_hotlist_bytes!r}", file=sys.stderr)
            return 2
        # byte budget implies hotlist on
        args.ssd_hotlist = True
        if not args.record_experts:
            args.record_experts = True

    from .server.auth import resolve_api_key

    try:
        api_key = resolve_api_key(args.api_key)
    except ValueError as exc:
        print(f"br: {exc}", file=sys.stderr)
        return 2
    if api_key is None and args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"br: listening on {args.host} with no API key: anyone who can reach this port can use "
              "and manage the server. Set BR_API_KEY (or --api-key) to require one.", file=sys.stderr)
    serve(
        args.model,
        host=args.host,
        port=args.port,
        n_gpu_layers=args.n_gpu_layers,
        n_ctx=args.ctx_size,
        # A directory of models and no context asked for: each MLX model gets
        # one sized for it, not the 4096 that suits a GGUF's allocated KV cache.
        n_ctx_auto=args.model_dir is not None and "ctx_size" not in explicit,
        n_batch=args.n_batch,
        n_ubatch=args.n_ubatch,
        n_seq_max=args.n_seq_max,
        n_threads=args.n_threads,
        n_threads_batch=args.n_threads_batch,
        flash_attn=not args.no_flash_attn,
        kv_unified=args.kv_unified,
        kv_type=args.kv_type,
        served_model_name=args.served_model_name,
        log_level=args.log_level,
        draft_model_path=args.draft_model,
        speculative=args.speculative,
        spec_max_drafts=args.spec_max_drafts,
        mlx_prefix_cache=args.mlx_prefix_cache,
        mlx_prefix_cache_size=args.mlx_prefix_cache_size,
        mlx_kv_bits=getattr(args, "mlx_kv_bits", None),
        model_dir=getattr(args, "model_dir", None),
        preload=getattr(args, "preload", None),
        mlx_batch=getattr(args, "mlx_batch", False),
        mlx_concurrency=args.concurrency_control,
        mlx_ngram_ssd=args.mlx_ngram_ssd,
        mlx_expert_ssd=args.mlx_expert_ssd,
        mlx_mtp=getattr(args, "mlx_mtp", False),
        mlx_mtp_depth=getattr(args, "mlx_mtp_depth", 0),
        prefix_cache=args.prefix_cache,
        prefix_cache_pins=getattr(args, "prefix_cache_pins", 2),
        prefix_cache_min_tokens=getattr(args, "prefix_cache_min_tokens", 256),
        record_experts=args.record_experts,
        ssd_hotlist=args.ssd_hotlist,
        ssd_hotlist_k=args.ssd_hotlist_k,
        ssd_hotlist_bytes=ssd_bytes,
        safety_config=args.safety_config,
        engine=args.engine,
        api_key=api_key,
    )
    return 0


def _no_safety_extra() -> str | None:
    try:
        from .safety import config  # noqa: F401
    except ImportError:
        return "--safety on needs the safety extra: pip install -e '.[serve,safety]'"
    return None


def _no_bundled_safety(model: str | None) -> str | None:
    """Why `--safety on` cannot work for this model, before its weights are loaded."""
    import json
    import pathlib

    try:
        from .safety.config import bundled_plan
    except ImportError:
        return "--safety on needs the safety extra: pip install -e '.[serve,safety]'"
    config = pathlib.Path(model or "") / "config.json"
    if not config.is_file():
        return None  # a Hub ID: the engine makes the same check once it has the files
    try:
        bundled_plan(json.loads(config.read_text()).get("model_type", ""))
    except ValueError as exc:
        return str(exc)
    return None


def _cmd_tune(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="br tune",
        description="Measure greedy decode speed per n-gram depth on this Mac "
                    "(report-only).",
    )
    _add_model_args(ap, required=True)
    ap.add_argument("--engine", default="metal", choices=("metal", "mlx"),
                    help="backend to tune (metal: GGUF file; mlx: weights dir)")
    ap.add_argument("--depths", default="off,2,4",
                    help="candidate grid, 'off' = autoregressive baseline (default off,2,4)")
    ap.add_argument("--reps", type=int, default=3,
                    help="repeats per candidate, median wins (default 3)")
    ap.add_argument("--max-tokens", type=int, default=64,
                    help="decode tokens per rep (default 64)")
    ap.add_argument("--prompt", default=None,
                    help="probe prompt (default: repetitive loop text; n-gram needs repeats)")
    ap.add_argument("--n-batch", type=int, default=512)
    _add_adapt_arg(ap)
    args = ap.parse_args(argv)

    from .tune import DEFAULT_PROMPT, bench_one, parse_depths, pick_winner, render

    try:
        depths = parse_depths(args.depths)
    except ValueError as exc:
        print(f"br tune: {exc}", file=sys.stderr)
        return 2
    if args.reps < 1 or args.max_tokens < 1:
        print("br tune: --reps and --max-tokens must be >= 1", file=sys.stderr)
        return 2

    adapt_rc = _adapt_ctx_or_die(args, _ctx_explicit(argv), "tune")
    if adapt_rc is not None:
        return adapt_rc

    if args.engine == "mlx":
        import pathlib
        if not pathlib.Path(args.model).is_dir():
            print(f"br tune: --engine mlx needs a weights dir, got {args.model!r}",
                  file=sys.stderr)
            return 2
        model: object = args.model
    else:
        if not args.model.endswith(".gguf"):
            print(f"br tune: --engine metal needs a .gguf file, got {args.model!r}",
                  file=sys.stderr)
            return 2
        from . import Model, ModelParams

        mp = ModelParams()
        mp.n_gpu_layers = args.n_gpu_layers
        model = Model(args.model, mp)

    prompt = args.prompt if args.prompt is not None else DEFAULT_PROMPT
    rows = [
        bench_one(model, backend=args.engine, prompt=prompt,
                  max_tokens=args.max_tokens, reps=args.reps,
                  n_ctx=args.ctx_size, n_batch=args.n_batch, depth=d)
        for d in depths
    ]
    print(render(rows, pick_winner(rows)))
    return 0


def _cmd_monitor(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="br monitor", description="Watch a running server (read-only; GET /v1/stats).")
    ap.add_argument("--server", default=os.environ.get("BR_HOST", "http://127.0.0.1:1919"))
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between samples (default 1)")
    ap.add_argument("--once", action="store_true", help="print one frame and exit")
    ap.add_argument("--json", action="store_true", help="one JSON object per sample")
    args = ap.parse_args(argv)
    if args.interval <= 0:
        print("br monitor: --interval must be positive", file=sys.stderr)
        return 2
    from .monitor import run

    return run(args.server, args.interval, once=args.once, as_json=args.json)


def _cmd_launch(argv: list[str]) -> int:
    from .agents import AGENTS, launch

    ap = argparse.ArgumentParser(
        prog="br launch",
        description="Run a coding agent against a running server. Arguments after -- go "
                    "to the agent. Its own configuration files are not touched.")
    ap.add_argument("agent", choices=sorted(AGENTS))
    ap.add_argument("--server", default=os.environ.get("BR_HOST", "http://127.0.0.1:1919"))
    ap.add_argument("--model", "-m", default=None, help="served model id (default: the first)")
    ap.add_argument("--dry-run", action="store_true", help="print the command and change nothing")
    extra: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1:]
    args = ap.parse_args(argv)
    return launch(args.agent, args.server, extra, model=args.model, dry_run=args.dry_run)


_COMMANDS = {
    "info": _cmd_info,
    "host": _cmd_host,
    "generate": _cmd_generate,
    "serve": _cmd_serve,
    "tune": _cmd_tune,
    "monitor": _cmd_monitor,
    "launch": _cmd_launch,
}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(f"usage: br <{'|'.join(_COMMANDS)}> [options]", file=sys.stderr)
        return 0 if argv else 2

    cmd, rest = argv[0], argv[1:]
    handler = _COMMANDS.get(cmd)
    if handler is None:
        print(f"br: unknown command {cmd!r}; expected one of {', '.join(_COMMANDS)}", file=sys.stderr)
        return 2
    return handler(rest)


if __name__ == "__main__":
    raise SystemExit(main())
