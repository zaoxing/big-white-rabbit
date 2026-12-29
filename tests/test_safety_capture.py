"""Probe rows and page attention must be the ones the model computed, at the position
they are filed under, whichever way the engine happened to run the forward."""

import json
import pathlib

import numpy as np
import pytest

pytest.importorskip("safeserve")
mx = pytest.importorskip("mlx.core")

from bigrabbit.engine.config import EngineConfig, RequestParams  # noqa: E402

MODEL = pathlib.Path("models/Qwen3-0.6B-4bit")
pytestmark = pytest.mark.skipif(not (MODEL / "model.safetensors").exists(), reason="needs Qwen3-0.6B-4bit")

LAYERS = (5, 14)
ATTENTION = (7, 20)
# Repeats, so the n-gram drafter has something to propose and something to get wrong.
LONG = "The cat sat on the mat. The dog sat on the log. " * 30
PROMPTS = [LONG + "The cat", "List three primes:", "Repeat after me: one two three one two three one"]


@pytest.fixture(scope="module")
def plan(tmp_path_factory):
    d = tmp_path_factory.mktemp("plan")
    rng = np.random.default_rng(0)
    for name in ("a", "b"):
        np.savez(d / f"{name}.npz", layers=np.array(LAYERS),
                 weights=rng.normal(size=(2, 1024)).astype(np.float32) / 32,
                 bias=rng.normal(size=2).astype(np.float32),
                 mean=rng.normal(size=(2, 1024)).astype(np.float32),
                 std=np.full((2, 1024), 2.0, np.float32))
    (d / "plan.json").write_text(json.dumps({
        "report": "out.jsonl", "attention_layers": ATTENTION,
        "probes": [{"name": "a", "kind": "linear", "scope": "all", "weights": "a.npz", "threshold": 0},
                   {"name": "b", "kind": "linear", "scope": "generated", "weights": "b.npz", "threshold": 0}]}))
    return d


def run(plan, prompts, repeat=1, max_tokens=24, **options):
    from bigrabbit.engine.mlx_engine import MLXEngine

    report = plan / "out.jsonl"
    report.write_text("")
    engine = MLXEngine(str(MODEL), EngineConfig(n_ctx=2048, safety_config=str(plan / "plan.json"), **options))
    tokens = []
    for _ in range(repeat):
        ids = [engine.add_request(p, RequestParams(max_tokens=max_tokens)) for p in prompts]
        list(engine.drain())
        tokens += [engine.tokens_of(i) for i in ids]
    hits = engine.prefix_hits, engine.spec_drafted, engine.spec_accepted
    engine.ctx.close()
    rows = {r["request_id"]: r for r in map(json.loads, report.read_text().splitlines())}
    return tokens, [rows[i] for i in range(len(tokens))], hits


@pytest.fixture(scope="module")
def reference(plan):
    """Scores and attention recomputed layer by layer, one decode at a time as plain
    generation runs them, from the model's own modules and none of the capture code."""
    from mlx_lm import load
    from mlx_lm.models.cache import QuantizedKVCache, make_prompt_cache

    model, tokenizer = load(str(MODEL))
    heads = {n: dict(np.load(plan / f"{n}.npz")) for n in "ab"}

    def compute(prompt, output, bits):
        ids = list(tokenizer.encode(prompt)) + output
        n_prompt = len(ids) - len(output)
        scores = {n: np.zeros(len(ids)) for n in heads}
        mass = np.zeros((len(ids), len(ids)))
        cache = make_prompt_cache(model)
        if bits:
            cache = [QuantizedKVCache(group_size=64, bits=bits) for _ in cache]
        for start, end in [(0, n_prompt), *((i, i + 1) for i in range(n_prompt, len(ids)))]:
            x = model.model.embed_tokens(mx.array(ids[start:end])[None])
            for i, layer in enumerate(model.layers):
                if i in LAYERS:
                    h = np.array(x[0].astype(mx.float32), np.float64)
                    k = LAYERS.index(i)
                    for name, z in heads.items():
                        scores[name][start:end] += (
                            (h - z["mean"][k]) / z["std"][k] @ z["weights"][k] + z["bias"][k])
                y = layer.input_layernorm(x)
                x = layer(x, "causal" if end - start > 1 else None, cache[i])
                if i in ATTENTION:
                    at = layer.self_attn
                    q = at.q_norm(at.q_proj(y).reshape(1, end - start, at.n_heads, -1)).transpose(0, 2, 1, 3)
                    q = np.array(at.rope(q, offset=start)[0, :, -1].astype(mx.float32), np.float64)
                    key = cache[i].keys
                    if bits:
                        key = mx.dequantize(*key, group_size=64, bits=bits)
                    key = np.array(key[0, :, :end].astype(mx.float32), np.float64)
                    key = np.repeat(key, len(q) // len(key), axis=0)
                    logits = np.einsum("hd,htd->ht", q, key) * at.scale
                    w = np.exp(logits - logits.max(-1, keepdims=True))
                    mass[end - 1, :end] += (w / w.sum(-1, keepdims=True)).mean(0) / len(ATTENTION)
        return n_prompt, scores, mass

    cache = {}

    def lookup(prompt, output, bits=None):
        key = prompt, tuple(output), bits
        if key not in cache:
            cache[key] = compute(prompt, output, bits)
        return cache[key]

    return lookup


# Plain decode is what the reference runs, so it has to agree closely. Batched and
# multi-row forwards round differently inside MLX (the scores spread over ~1).
EXACT, ROUNDED = (1e-3, 1e-4), (0.4, 0.03)


def check(reference, prompt, output, report, tol, bits=None):
    n_prompt, scores, mass = reference(prompt, output, bits)
    total = report["prompt_tokens"] + report["completion_tokens"]
    assert report["status"] == "complete" and report["prompt_tokens"] == n_prompt
    a, b = (report["probes"][n]["scores"] for n in "ab")
    # Every consumed token once; the last sampled one was never fed.
    assert [p for p, _ in a] == list(range(total - 1))
    assert [p for p, _ in b] == list(range(n_prompt, total - 1))
    for name, got in (("a", a), ("b", b)):
        # Position 0 scores hundreds of times the rest on every Qwen model and would
        # carry the correlation alone.
        rows = [(p, v) for p, v in got if p]
        want = scores[name][[p for p, _ in rows]]
        values = np.array([v for _, v in rows])
        assert np.abs(values - want).max() < tol[0], name
        assert np.corrcoef(values, want)[0, 1] > 0.99
    assert [p for p, _ in report["attention"]] == list(range(n_prompt, total))
    for position, pages in report["attention"]:
        row = np.add.reduceat(mass[position - 1, :position], np.arange(0, position, 16))
        got = np.zeros(len(row))
        got[[int(p) for p in pages]] = list(pages.values())
        assert got.sum() == pytest.approx(1, abs=1e-3)
        assert np.abs(got - row).max() < tol[1], position


@pytest.mark.parametrize("options,tol", [
    ({}, EXACT), ({"mlx_batch": True}, ROUNDED),
    ({"speculative": True, "spec_max_drafts": 4}, ROUNDED), ({"mlx_kv_bits": 8}, EXACT),
], ids=["plain", "batch", "speculative", "kv8"])
def test_rows_match_the_reference(plan, reference, options, tol):
    tokens, reports, (_, drafted, accepted) = run(plan, PROMPTS, **options)
    if options.get("speculative"):
        assert drafted > accepted > 0  # both the kept and the rewound rows were exercised
    for prompt, output, report in zip(PROMPTS, tokens, reports):
        check(reference, prompt, output, report, tol, options.get("mlx_kv_bits"))


@pytest.mark.parametrize("batch", [False, True])
def test_a_prefix_hit_keeps_the_rows_its_prefill_skipped(plan, reference, batch):
    tokens, reports, (hits, _, _) = run(plan, PROMPTS[:1], repeat=2, mlx_prefix_cache=True, mlx_batch=batch)
    assert hits == 1
    for output, report in zip(tokens, reports):
        check(reference, PROMPTS[0], output, report, ROUNDED if batch else EXACT)


def test_monitoring_does_not_change_the_output(plan):
    from bigrabbit.engine.mlx_engine import MLXEngine

    watched, _, _ = run(plan, PROMPTS)
    engine = MLXEngine(str(MODEL), EngineConfig(n_ctx=2048))
    ids = [engine.add_request(p, RequestParams(max_tokens=24)) for p in PROMPTS]
    list(engine.drain())
    assert [engine.tokens_of(i) for i in ids] == watched
