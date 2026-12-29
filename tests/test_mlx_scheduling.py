"""Batch scheduling and prefix sharing: who runs when must never change what comes out."""

import pathlib
import random

import pytest

mx = pytest.importorskip("mlx.core")

import bigrabbit.engine.mlx_engine as module  # noqa: E402
from bigrabbit.engine.aimd import Aimd  # noqa: E402
from bigrabbit.engine.config import EngineConfig, RequestParams  # noqa: E402
from bigrabbit.engine.mlx_engine import MLXEngine, _chunks, _common_prefix  # noqa: E402

MODEL = pathlib.Path("models/Qwen3-0.6B-4bit")
needs_model = pytest.mark.skipif(not (MODEL / "model.safetensors").exists(), reason="needs Qwen3-0.6B-4bit")


# --- AIMD -------------------------------------------------------------------------------


def settle(speed, cap, *, demand=99, steps=6000, noise=0.03):
    """Drive the controller with a load whose tokens/s depend only on the row count."""
    rng = random.Random(0)
    control = Aimd(cap, round_steps=16)
    control.demand = demand
    seen = []
    for _ in range(steps):
        rows = min(control.target, demand)
        control.on_step(rows, rows / (speed(rows) * rng.uniform(1 - noise, 1 + noise)))
        control.take_cut()
        seen.append(control.origin)
    return max(set(seen[steps // 2:]), key=seen[steps // 2:].count)


def test_aimd_finds_the_fastest_width():
    assert settle(lambda k: 100 - 6 * (k - 3) ** 2 + 60, 8) == 3      # a peak below the ceiling
    assert settle(lambda k: 60 + 10 * k, 8) == 8                      # more is always better
    assert settle(lambda k: 100 / k, 8) == 1                          # more is always worse


def test_aimd_halves_when_the_load_gets_heavier():
    control = Aimd(8, round_steps=4)
    control.probing, control.demand = False, 8
    for speed in (100, 60, 35):
        control.candidate = None
        control.target = 8
        control._end_round(speed)
    assert control.origin == 4 and control.take_cut() and not control.take_cut()


# --- helpers ------------------------------------------------------------------------------


def test_chunks_cover_the_range_and_break_at_the_cut():
    n = module._PREFILL_CHUNK
    assert list(_chunks(0, 2 * n + 1)) == [(0, n), (n, 2 * n), (2 * n, 2 * n + 1)]
    assert list(_chunks(0, n, 5)) == [(0, 5), (5, n)]
    assert list(_chunks(0, 5000, 100, module._SOLO_CHUNK)) == [(0, 100), (100, 2148), (2148, 4196), (4196, 5000)]
    assert list(_chunks(7, 9, 5)) == [(7, 9)] and list(_chunks(3, 3)) == []


def test_common_prefix():
    assert _common_prefix((1, 2, 3), (1, 2, 4)) == 2 and _common_prefix((1,), (1, 2)) == 1
    assert _common_prefix((), (1,)) == 0 and _common_prefix((2,), (1,)) == 0


@pytest.mark.parametrize("kw", [{"mlx_concurrency": "learn"}, {"mlx_concurrency": "aimd"}])
def test_a_concurrency_setting_that_cannot_apply_is_refused(kw):
    with pytest.raises(ValueError, match="mlx_concurrency"):
        MLXEngine("nowhere", EngineConfig(**kw))


# --- on a model ---------------------------------------------------------------------------

LONG = "Rabbits eat grass, hay and leafy greens. They live in burrows. " * 90
SHORT = ["Name three colours.", "Write a haiku about rain.", "What is a prime number?", "Say hello."]


def engine(**options):
    return MLXEngine(str(MODEL), EngineConfig(n_ctx=4096, mlx_batch=True, **options))


@needs_model
def test_streams_keep_moving_while_a_long_prompt_joins(monkeypatch):
    def run(budget):
        monkeypatch.setattr(module, "_JOIN_BUDGET", budget)
        eng = engine()
        a = eng.add_request(SHORT[1], RequestParams(max_tokens=40, stop_at_eog=False))
        for _ in range(4):
            eng.step()
        b = eng.add_request(LONG + "Summarise.", RequestParams(max_tokens=12))
        got = []
        while b in eng._states and not eng.state(b).output_tokens:
            got.append(sum(o.request_id == a for o in eng.step()))
        list(eng.drain())
        return got, eng.tokens_of(a), eng.tokens_of(b), len(eng.state(b).prompt)

    gaps, a, b, n = run(module._PREFILL_CHUNK)
    assert len(gaps) == -(-n // module._PREFILL_CHUNK) > 2 and all(g == 1 for g in gaps)
    whole, a_whole, b_whole, _ = run(1 << 30)
    assert len(whole) == 1  # what a join used to be: one step, however long the prompt
    assert b == b_whole and a[:20] == a_whole[:20]


def test_weights_are_wired_only_while_a_long_prompt_is_read(monkeypatch):
    limits = []
    monkeypatch.setattr(mx, "set_wired_limit", limits.append)
    with module._pinned(module._SOLO_CHUNK):
        assert limits == []
    with module._pinned(9999), module._pinned(9999):  # two engines
        assert len(limits) == 1 and limits[0] > 0
    assert limits[1:] == [0]
    with pytest.raises(RuntimeError), module._pinned(9999):
        raise RuntimeError
    assert limits[-1] == 0 and len(limits) == 4


@needs_model
def test_a_parked_request_resumes_where_it_stopped():
    alone = []
    for p in SHORT[:2]:
        eng = engine()
        r = eng.add_request(p, RequestParams(max_tokens=30))
        list(eng.drain())
        alone.append(eng.tokens_of(r))

    eng = engine(mlx_concurrency="aimd", n_seq_max=2)
    ids = [eng.add_request(p, RequestParams(max_tokens=30)) for p in SHORT[:2]]
    for _ in range(8):
        eng.step()
    eng._control._set(1)
    eng._control.cut = True
    eng.step()
    assert eng._batch.rows == ids[:1] and list(eng._parked) == ids[1:]
    frozen = len(eng.state(ids[1]).output_tokens)
    for _ in range(5):
        eng.step()
    assert len(eng.state(ids[1]).output_tokens) == frozen
    list(eng.drain())  # the first finishes, which makes room for the second
    assert [eng.tokens_of(i) for i in ids] == alone and eng.parked_total == 1


@needs_model
def test_requests_above_the_target_queue_and_cancel_cleanly():
    eng = engine(mlx_concurrency="aimd", n_seq_max=4)
    eng._control._set(2)
    eng._control.origin = 2
    ids = [eng.add_request(p, RequestParams(max_tokens=12)) for p in SHORT]
    for _ in range(3):
        eng.step()
    assert eng._batch.rows == ids[:2] and eng.concurrency_limit == 2
    assert eng.cancel(ids[2])
    list(eng.drain())
    assert [len(eng.tokens_of(i)) > 0 for i in ids] == [True, True, False, True]
    assert not eng._parked and not eng._joining


@needs_model
@pytest.mark.parametrize("batch", [False, True])
def test_a_shared_beginning_is_reused_and_does_not_change_the_answer(batch):
    head = LONG[: len(LONG) // 3]
    asks = [head + "Question: what do rabbits eat?", head + "Question: where do they live?"]
    params = RequestParams(max_tokens=16)

    def run(prompts, **options):
        eng = MLXEngine(str(MODEL), EngineConfig(n_ctx=4096, mlx_batch=batch, **options))
        out = []
        for p in prompts:
            r = eng.add_request(p, params)
            list(eng.drain())
            out.append(eng.tokens_of(r))
        return out, eng

    cold = [run([p])[0][0] for p in asks]
    warm, eng = run([*asks, asks[0]], mlx_prefix_cache=True, mlx_prefix_cache_size=4)
    assert warm == [*cold, cold[0]]
    assert eng.prefix_partial_hits == 1 and eng.prefix_hits == 2
    shared = _common_prefix(*(eng.tokenize(p) for p in asks))
    assert eng.prefix_hit_tokens == shared + len(eng.tokenize(asks[0]))


# --- hybrid (recurrent + attention) ---------------------------------------------------------


@pytest.fixture
def hybrid(monkeypatch):
    """A random 8-layer Qwen3.5-style model behind the 0.6B tokenizer: nonsense text,
    real gated-delta state that cannot be rewound."""
    if not (MODEL / "tokenizer.json").exists():
        pytest.skip("needs the Qwen3-0.6B-4bit tokenizer")
    import mlx_lm
    from mlx_lm.models import qwen3_5
    from mlx_lm.utils import load_tokenizer

    mx.random.seed(0)
    model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": {
        "model_type": "qwen3_5_text", "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 8,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "vocab_size": 151936,
        "linear_num_value_heads": 4, "linear_num_key_heads": 4, "linear_key_head_dim": 32,
        "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4, "full_attention_interval": 4,
        "tie_word_embeddings": True, "max_position_embeddings": 4096,
        "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25, "rope_type": "default"}}}))
    mx.eval(model.parameters())
    tokenizer = load_tokenizer(MODEL)
    monkeypatch.setattr(mlx_lm, "load", lambda path: (model, tokenizer))
    # The layer list and class names moved between mlx-lm versions; remember the classes.
    layers = getattr(model, "language_model", model).layers
    parts = [m for layer in layers for m in (layer, getattr(layer, "self_attn", None)) if m is not None]
    classes = [type(m) for m in parts]

    def make(**options):
        # Monitoring swaps the classes of the layers it observes; give each engine plain ones.
        for part, cls in zip(parts, classes):
            part.__class__ = cls
        return MLXEngine("hybrid", EngineConfig(n_ctx=4096, **options))

    return make


SYSTEM = f"<|im_start|>system\n{LONG[:6000]}<|im_end|>\n"
CHATS = [f"{SYSTEM}<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
         for q in ("What do rabbits eat, and when?", "Where do they live?")]


@pytest.mark.parametrize("batch", [False, True])
def test_a_new_conversation_starts_from_the_system_prompt(hybrid, batch):
    params = RequestParams(max_tokens=10, stop_at_eog=False)
    eng = hybrid(mlx_batch=batch, mlx_prefix_cache=True, mlx_prefix_cache_size=1)
    out = []
    for p in CHATS:
        r = eng.add_request(p, params)
        list(eng.drain())
        out.append(eng.tokens_of(r))
    system = len(eng.tokenize(SYSTEM)) - 1  # up to the end token, not the newline after it
    assert eng.prefix_hit_tokens == system and eng.prefix_partial_hits == 1
    for p, got in zip(CHATS, out):
        cold = hybrid(mlx_batch=batch)
        r = cold.add_request(p, params)
        list(cold.drain())
        assert cold.tokens_of(r) == got


@pytest.mark.parametrize("batch", [False, True])
def test_monitoring_reads_a_hybrid_model_through_a_shared_prefix(hybrid, tmp_path, batch):
    pytest.importorskip("safeserve")
    import json

    import numpy as np

    rng = np.random.default_rng(0)
    np.savez(tmp_path / "p.npz", layers=[2, 5], weights=rng.normal(size=(2, 128)).astype(np.float32),
             bias=np.zeros(2, np.float32))
    plan = {"report": "out.jsonl", "attention_layers": [3, 7],
            "probes": [{"name": "p", "kind": "linear", "scope": "all", "weights": "p.npz", "threshold": 0}]}
    (tmp_path / "plan.json").write_text(json.dumps(plan))

    def run(prompts, **options):
        (tmp_path / "out.jsonl").write_text("")
        eng = hybrid(mlx_batch=batch, safety_config=str(tmp_path / "plan.json"), **options)
        for p in prompts:
            eng.add_request(p, RequestParams(max_tokens=10, stop_at_eog=False))
            list(eng.drain())
        hits = eng.prefix_partial_hits
        eng.ctx.close()
        return hits, [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]

    _, (cold,) = run(CHATS[1:])
    hits, warm = run(CHATS, mlx_prefix_cache=True)
    assert hits == 1 and warm[1]["status"] == "complete"
    a, b = (np.array(r["probes"]["p"]["scores"]) for r in (cold, warm[1]))
    assert a.shape == b.shape and (a[:, 0] == b[:, 0]).all()
    assert np.abs(a[:, 1] - b[:, 1]).max() < 1e-2 * np.abs(a[:, 1]).max()
    for (p, x), (q, y) in zip(cold["attention"], warm[1]["attention"]):
        assert p == q and x.keys() == y.keys()
        assert max(abs(x[k] - y[k]) for k in x) < 1e-3
    # A linear layer has no attention to observe.
    plan["attention_layers"] = [2]
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match=r"available: \(3, 7\)"):
        hybrid(safety_config=str(tmp_path / "plan.json"))


@needs_model
def test_freed_buffers_do_not_pile_up():
    before = mx.set_cache_limit(64 << 30)
    try:
        engine = MLXEngine(str(MODEL), EngineConfig(n_ctx=4096))
        engine.add_request("word " * 2500, RequestParams(max_tokens=8))
        list(engine.drain())
        assert mx.get_cache_memory() <= module._POOL_BYTES
        engine.ctx.close()
        assert mx.set_cache_limit(before) == module._POOL_BYTES
    finally:
        mx.set_cache_limit(before)
