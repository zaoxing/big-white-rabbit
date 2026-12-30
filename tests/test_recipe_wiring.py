"""Recipe -> serve() wiring: every recipe key must reach the engine.

Regression guard for T14, where serve() silently dropped speculative /
spec_max_drafts / n_threads / n_ubatch (recipe spec=True never took
effect), and for the review findings on f01a0c3 (flash_attn no-op,
explicit flags clobbered, draft+spec conflict).
"""

from __future__ import annotations

import json
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture
def rootdir(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    return REPO_ROOT


def _serve_kwargs(monkeypatch, argv):
    """Run _cmd_serve with serve() mocked; return (rc, kwargs)."""
    from bigrabbit.server import launch

    captured = {}

    def mock_serve(model_path, **kw):
        captured["model"] = model_path
        captured.update(kw)
        return 0

    monkeypatch.setattr(launch, "serve", mock_serve)
    from bigrabbit.cli import _cmd_serve

    rc = _cmd_serve(argv)
    return rc, captured


@pytest.fixture
def metal_recipe(tmp_path):
    """A recipe that sets the knobs a GGUF model is tuned with."""
    path = tmp_path / "metal.json"
    path.write_text(json.dumps({
        "model": "models/x.gguf", "engine": "metal", "n_ctx": 8192, "n_batch": 2048, "n_ubatch": 512,
        "n_seq_max": 2, "n_threads": 0, "n_threads_batch": 0, "kv_unified": True, "speculative": True,
        "spec_max_drafts": 4, "prefix_cache": True, "flash_attn": True}))
    return str(path)


def test_kv_type_flag_and_recipe_key_reach_serve(monkeypatch, rootdir, tmp_path, metal_recipe):
    """--kv-type is llama.cpp's type_k/type_v; the default stays f16, a
    recipe can set it, and an explicit flag wins over the recipe."""
    rc, kw = _serve_kwargs(monkeypatch, ["--recipe", metal_recipe])
    assert rc == 0 and kw["kv_type"] == "f16"
    rc, kw = _serve_kwargs(monkeypatch, ["--recipe", metal_recipe, "--kv-type", "q8_0"])
    assert rc == 0 and kw["kv_type"] == "q8_0"
    recipe = tmp_path / "r.json"
    recipe.write_text('{"model": "models/x.gguf", "engine": "metal", "kv_type": "q4_0"}')
    rc, kw = _serve_kwargs(monkeypatch, ["--recipe", str(recipe)])
    assert rc == 0 and kw["kv_type"] == "q4_0"


def test_a_recipe_forwards_every_tuned_knob(monkeypatch, rootdir, metal_recipe):
    rc, kw = _serve_kwargs(monkeypatch, ["--recipe", metal_recipe])
    assert rc == 0
    assert kw["engine"] == "metal"
    assert kw["n_ctx"] == 8192
    assert kw["n_batch"] == 2048
    assert kw["n_ubatch"] == 512
    assert kw["n_seq_max"] == 2
    assert kw["n_threads"] == 0
    assert kw["n_threads_batch"] == 0
    assert kw["kv_unified"] is True
    assert kw["speculative"] is True
    assert kw["spec_max_drafts"] == 4
    assert kw["prefix_cache"] is True
    assert kw["flash_attn"] is True


@pytest.mark.parametrize("name", ["qwen4", "Qwen4", "35b"])
def test_the_qwen4_recipe_forwards_what_was_measured(monkeypatch, rootdir, name):
    """Qwen4 on MLX weights: prefix cache and batching on, as benchmarked; everything loaded."""
    rc, kw = _serve_kwargs(monkeypatch, ["--recipe", name])
    assert rc == 0
    assert kw["engine"] == "mlx"
    assert kw["model"] == "models/Qwen4-35B-A3B-4bit-text"
    assert kw["n_ctx"] == 32768 and kw["n_seq_max"] == 4
    assert kw["mlx_prefix_cache"] is True and kw["mlx_batch"] is True
    assert kw["speculative"] is False
    assert kw["mlx_ngram_ssd"] is False and kw["mlx_expert_ssd"] == 0
    assert kw["safety_config"] is None


def test_the_retired_recipes_are_not_found(monkeypatch, rootdir, capsys):
    for name in ("27b", "30b", "30b-mlx"):
        rc, _ = _serve_kwargs(monkeypatch, ["--recipe", name])
        assert rc == 2 and "not found" in capsys.readouterr().err


def test_explicit_flag_beats_recipe(monkeypatch, rootdir, metal_recipe):
    rc, kw = _serve_kwargs(monkeypatch, ["--recipe", metal_recipe, "--n-seq-max", "8"])
    assert rc == 0
    assert kw["n_seq_max"] == 8


def test_no_flash_attn_flag_reaches_engine(monkeypatch, rootdir, metal_recipe):
    rc, kw = _serve_kwargs(monkeypatch, ["--recipe", metal_recipe, "--no-flash-attn"])
    assert rc == 0
    assert kw["flash_attn"] is False


def test_draft_model_disables_spec_with_warning(monkeypatch, rootdir, capsys, metal_recipe):
    rc, kw = _serve_kwargs(
        monkeypatch, ["--recipe", metal_recipe, "--draft-model", "models/tiny.gguf"]
    )
    assert rc == 0
    assert kw["draft_model_path"] == "models/tiny.gguf"
    assert kw["speculative"] is False
    assert "speculation" in capsys.readouterr().err.lower()


def test_a_model_directory_without_a_context_asks_for_one_per_model(monkeypatch, rootdir, tmp_path):
    """What the Mac app runs: `serve --model-dir DIR --host H --port P`."""
    rc, kw = _serve_kwargs(monkeypatch, ["--model-dir", str(tmp_path)])
    assert rc == 0 and kw["n_ctx_auto"] is True
    rc, kw = _serve_kwargs(monkeypatch, ["--model-dir", str(tmp_path), "--ctx-size", "8192"])
    assert rc == 0 and kw["n_ctx_auto"] is False and kw["n_ctx"] == 8192
    rc, kw = _serve_kwargs(monkeypatch, ["-m", str(tmp_path), "--engine", "mlx"])
    assert rc == 0 and kw["n_ctx_auto"] is False


def test_unknown_recipe_key_rejected(monkeypatch, rootdir, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"model": "m", "n_ctx": 1024, "bogus_knob": 1}))
    rc, _ = _serve_kwargs(monkeypatch, ["--recipe", str(bad)])
    assert rc == 2


def test_missing_model_without_recipe_fails(monkeypatch, rootdir):
    from bigrabbit.cli import _cmd_serve

    assert _cmd_serve([]) == 2


# -- MTP-head speculation (SPEC-mlx-mtp-draft.md) ----------------------------
#
# Same guard as the rest of this file: a knob that never reaches the engine is
# worse than one that fails loudly. mlx_mtp is off by default because it is
# output-identical but SLOWER on mlx-lm 0.31.3 (the trunk forward is linear in
# rows), so these pin reachability, not a recommendation to enable it.


def test_mlx_mtp_defaults_off(monkeypatch, rootdir, tmp_path):
    rc, kw = _serve_kwargs(
        monkeypatch, ["-m", str(tmp_path), "--engine", "mlx"]
    )
    assert rc == 0
    assert kw["mlx_mtp"] is False
    assert kw["mlx_mtp_depth"] == 0


def test_mlx_mtp_flag_reaches_serve(monkeypatch, rootdir, tmp_path):
    rc, kw = _serve_kwargs(
        monkeypatch,
        ["-m", str(tmp_path), "--engine", "mlx", "--mlx-mtp", "--mlx-mtp-depth", "2"],
    )
    assert rc == 0
    assert kw["mlx_mtp"] is True
    assert kw["mlx_mtp_depth"] == 2


def test_mlx_mtp_recipe_keys_are_accepted(monkeypatch, rootdir, tmp_path):
    """A recipe carrying mlx_mtp must not be rejected as an unknown key."""
    recipe = tmp_path / "mtp.json"
    recipe.write_text(
        json.dumps(
            {
                "model": str(tmp_path),
                "engine": "mlx",
                "n_ctx": 4096,
                "mlx_mtp": True,
                "mlx_mtp_depth": 3,
            }
        )
    )
    rc, kw = _serve_kwargs(monkeypatch, ["--recipe", str(recipe)])
    assert rc == 0, "recipe with mlx_mtp was rejected"
    assert kw["mlx_mtp"] is True
    assert kw["mlx_mtp_depth"] == 3


def test_serve_accepts_every_kwarg_the_cli_passes(monkeypatch, rootdir, tmp_path):
    """The mocked-serve tests above cannot see serve()'s real signature.

    Regression: --mlx-mtp reached _cmd_serve and was forwarded to serve(),
    which did not accept it -- every mocked test passed while the real server
    died with TypeError on startup. Compare against the true signature.
    """
    import inspect

    from bigrabbit.server import launch

    real_params = set(inspect.signature(launch.serve).parameters)
    _rc, kw = _serve_kwargs(
        monkeypatch,
        ["-m", str(tmp_path), "--engine", "mlx", "--mlx-mtp", "--mlx-mtp-depth", "2"],
    )
    passed = set(kw) - {"model"}  # model is positional
    missing = sorted(passed - real_params)
    assert not missing, f"serve() would TypeError on: {missing}"


# -- the same number in three places -------------------------------------------


def _serve_help() -> str:
    """`br serve --help` as the user sees it, whitespace-normalised.

    Taken from the rendered output rather than the parser object because
    each subcommand builds its ArgumentParser inside its own function --
    there is no module-level parser to introspect. argparse wraps on
    whitespace, so a token like `15.7` is never split; collapsing runs of
    whitespace is enough to make the text searchable.
    """
    import contextlib
    import io

    from bigrabbit.cli import _cmd_serve

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.suppress(SystemExit):
        _cmd_serve(["--help"])
    return " ".join(buf.getvalue().split())


@pytest.mark.parametrize("shorthand", ["qwen4"])
def test_recipe_help_quotes_the_recipes_own_bench(rootdir, shorthand):
    """The throughput figure lives in three places -- the recipe JSON's
    `bench.tok_s`, the README table, and this help string -- and it has now
    drifted twice. T18 caught README vs recipe (13.2 vs 10.9) and fixed the
    README; the CLI kept saying 13.2 for another five turns because nothing
    compared them.

    The JSON is the source of truth: it is written by whoever ran the bench.
    """
    bench = json.loads(
        (rootdir / "models" / "recipes" / f"{shorthand}.json").read_text()
    )["bench"]
    measured = bench["tok_s"]
    assert f"{measured}" in _serve_help(), (
        f"--recipe help does not quote {shorthand}.json's measured "
        f"{measured} tok/s; one of the two is stale"
    )


def test_recipe_help_names_no_retired_recipe():
    """The 27B and 30B recipes are gone; their shorthands and figures must not linger in the help."""
    text = _serve_help()
    assert not any(old in text for old in ("27b", "30b", "15.7", "58.2", "13.2"))


def test_serve_accepts_every_flag_the_macos_app_passes(monkeypatch, rootdir, tmp_path):
    """The menubar app spawns `br serve` with a fixed argv (ServerProcess
    .makeArguments). A flag it passes that argparse rejects exits 2 and the
    app can never start a server -- that is exactly how --base-path shipped
    broken. Parse the app's argv here so the two cannot drift apart.
    """
    argv = ["--model-dir", str(tmp_path), "--host", "127.0.0.1",
            "--port", "1919", "--mlx-batch", "--preload", "first", "--safety", "on"]
    rc, kw = _serve_kwargs(monkeypatch, argv)
    assert rc == 0, f"br serve rejected the app's argv: {argv}"
    assert kw["preload"] == "first"
    assert kw["model_dir"] == str(tmp_path)
    assert kw["mlx_batch"] is True and kw["safety_config"] == "on"
    # ...and what it does not pass still means what the app relies on.
    assert kw["n_ctx_auto"] is True and kw["speculative"] is False and kw["mlx_mtp"] is False


# -- br's own log output -----------------------------------------------------


def test_br_loggers_reach_a_handler_under_serve():
    """br's INFO records must actually be emitted.

    uvicorn configures only its own logger namespace and leaves the root
    logger without a handler, so `logging.lastResort` dropped everything br
    logged below WARNING. The packaged app's server.log therefore never said
    whether `--preload` warmed a model -- the one place a user would look.
    """
    import logging

    from bigrabbit.server.launch import _configure_br_logging

    br_logger = logging.getLogger("bigrabbit")
    saved = (list(br_logger.handlers), br_logger.level, br_logger.propagate)
    try:
        br_logger.handlers.clear()
        _configure_br_logging("info")
        assert br_logger.handlers, "br records would go to lastResort"
        assert br_logger.isEnabledFor(logging.INFO)
        # Scoped to br: turning our own logging on must not also switch on
        # INFO chatter from transformers / httpx / mlx.
        assert not logging.getLogger().handlers or br_logger.propagate is False
    finally:
        br_logger.handlers[:] = saved[0]
        br_logger.setLevel(saved[1])
        br_logger.propagate = saved[2]
