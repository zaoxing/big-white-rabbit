"""Draft-model speculation (SPEC-draft-model.md, T7a/T7b).

Mechanics tests run on BR_TEST_MODEL (any arch: acceptance never depends on
the pairing, only the rate does). Integration uses a second instance of the
SAME file as the draft -- vocab-identical by construction -- so the full
propose/verify/sync loop runs fast. The 27B<-4B pairing is economics only
(manual bench), not correctness.
"""

from __future__ import annotations

import os

import bigrabbit
import pytest
from bigrabbit.engine.draft import DraftEngine

MODEL_PATH = os.environ.get("BR_TEST_MODEL")

pytestmark = pytest.mark.skipif(
    not MODEL_PATH or not os.path.exists(MODEL_PATH),
    reason="set BR_TEST_MODEL to a .gguf path to run draft tests",
)

# Long enough to span several prefill chunks at n_batch=64 below.
PROMPT = "word " * 100


@pytest.fixture(scope="module")
def model() -> bigrabbit.Model:
    return bigrabbit.Model(MODEL_PATH, bigrabbit.ModelParams())


def make_draft(model: bigrabbit.Model) -> DraftEngine:
    return DraftEngine(model, n_ctx=512, n_seq_max=2, n_batch=64)


def prompt_tokens(model: bigrabbit.Model) -> list[int]:
    return list(model.tokenize(PROMPT, add_special=True, parse_special=True))


def test_prepare_leaves_pending_continuation(model: bigrabbit.Model) -> None:
    draft = make_draft(model)
    tokens = prompt_tokens(model)
    assert len(tokens) > 64, "prompt must span several chunks"
    draft.prepare(0, 0, tokens)
    first = draft.propose(0, 1)
    assert len(first) == 1 and isinstance(first[0], int)


def test_propose_is_greedily_deterministic(model: bigrabbit.Model) -> None:
    """Same prompt, fresh slot each time -> identical drafts (greedy)."""
    draft = make_draft(model)
    tokens = prompt_tokens(model)
    draft.prepare(0, 0, tokens)
    first_run = draft.propose(0, 4)
    draft.release(0)
    draft.prepare(1, 0, tokens)
    assert draft.propose(1, 4) == first_run


def test_sync_advances_and_propose_continues(model: bigrabbit.Model) -> None:
    """The engine's position convention, end to end: the target's base token
    is fed at its own cell before the first propose, drafts then occupy
    base+1.., and a verify confirms ONLY the new token at base+1+matched
    (matched drafts already sit at the right cells)."""
    draft = make_draft(model)
    tokens = prompt_tokens(model)
    draft.prepare(0, 0, tokens)
    base_pos = len(tokens)
    base_token = 9999 % model.n_vocab
    draft.sync(0, base_pos, [base_token])
    assert draft._pos[0] == base_pos + 1
    drafts = draft.propose(0, 4)
    assert len(drafts) == 4
    assert draft._pos[0] == base_pos + 1 + 4
    # Two drafts matched, the third rejected: the target's token replaces it.
    matched, new_token = 2, (drafts[2] + 1) % model.n_vocab
    confirmed = base_pos + 1 + matched
    draft.sync(0, confirmed, [new_token])
    assert draft._pos[0] == confirmed + 1
    continued = draft.propose(0, 2)
    assert len(continued) == 2
    assert draft._pos[0] == confirmed + 1 + 2


def test_sync_after_full_match_stays_consecutive(model: bigrabbit.Model) -> None:
    """All four drafts matched: the bonus token lands one past the last
    proposal, which is a consecutive write only because the base token was
    fed first (prompt-only preparation would leave the drafts one cell
    short and the bonus write would gap)."""
    draft = make_draft(model)
    tokens = prompt_tokens(model)
    draft.prepare(0, 0, tokens)
    base_pos = len(tokens)
    draft.sync(0, base_pos, [9999 % model.n_vocab])
    drafts = draft.propose(0, 4)
    bonus_pos = base_pos + 1 + len(drafts)
    draft.sync(0, bonus_pos, [(drafts[-1] + 1) % model.n_vocab])
    assert draft._pos[0] == bonus_pos + 1
    assert len(draft.propose(0, 1)) == 1


def test_propose_zero_is_noop(model: bigrabbit.Model) -> None:
    draft = make_draft(model)
    draft.prepare(0, 0, prompt_tokens(model))
    assert draft.propose(0, 0) == []
    assert len(draft.propose(0, 2)) == 2


def test_unknown_request_ids(model: bigrabbit.Model) -> None:
    draft = make_draft(model)
    with pytest.raises(KeyError):
        draft.propose(99, 2)
    with pytest.raises(KeyError):
        draft.sync(99, 0, [1])
    draft.release(99)  # tolerant, like _retire


def test_empty_prompt_rejected(model: bigrabbit.Model) -> None:
    draft = make_draft(model)
    with pytest.raises(ValueError, match="zero tokens"):
        draft.prepare(0, 0, [])


def test_draft_target_gate_rejects_hybrids() -> None:
    """Hybrid targets must fail loud: measured deterministic divergence on
    27B once foreign decodes interleave with multi-row target decodes
    (upstream #20075 class; our pin predates the fix)."""
    from bigrabbit.engine.metal_engine import check_draft_target

    for arch in ("qwen35", "qwen35moe", "lfm2", "deepseek4"):
        with pytest.raises(ValueError, match="hybrid"):
            check_draft_target(arch)


def test_draft_target_gate_allows_attention_and_unknown() -> None:
    """Attention targets are exact by construction (cell-drop rewinds); the
    0.5B/8B integration below exercises them. Unknown archs fail open."""
    from bigrabbit.engine.metal_engine import check_draft_target

    for arch in ("qwen2", "qwen3", "llama", None, "", "something-new"):
        check_draft_target(arch)


# NOTE: no end-to-end refusal test here on purpose. Refusal needs a hybrid
# target, and stubbing `meta_val` to "qwen35" on attention weights trips the
# T5a snapshot gate first (llama clamps n_rs_seq to 0 without recurrent
# state) -- an impossible state, not the real path. The gate LOGIC is pinned
# above; the real 27B refusal is bench evidence (SPEC-draft-model.md).


def _run(model: bigrabbit.Model, draft_model: bigrabbit.Model | None) -> bigrabbit.MetalEngine:
    config = bigrabbit.EngineConfig(n_ctx=512, n_seq_max=1)
    engine = bigrabbit.MetalEngine(model, config, draft_model=draft_model)
    engine.add_request(
        "Count: " + " ".join(str(i % 10) for i in range(24)),
        bigrabbit.RequestParams(temp=0.0, max_tokens=16, stop_at_eog=False),
    )
    list(engine.drain())
    return engine


def test_draft_on_off_byte_identical(model: bigrabbit.Model) -> None:
    """The invariant, draft-sourced: a second same-file model drafts."""
    draft_model = bigrabbit.Model(MODEL_PATH, bigrabbit.ModelParams())
    plain = _run(model, None)
    spec = _run(model, draft_model)
    plain_id = plain._next_request_id - 1
    spec_id = spec._next_request_id - 1
    assert spec.tokens_of(spec_id) == plain.tokens_of(plain_id)
    assert spec.state(spec_id).finish_reason == plain.state(plain_id).finish_reason


def test_draft_full_match_keeps_positions_consecutive(model: bigrabbit.Model) -> None:
    """A same-file draft on a repetitive prompt matches every draft on the
    very first verify. The draft context must then already sit one cell past
    its last proposal (the target's base token fed before the first propose),
    so the bonus token syncs consecutively instead of leaving a gap that
    llama.cpp rejects ("sequence positions must remain consecutive"). Output
    stays byte-identical to the plain path either way."""
    # No trailing space: the continuation is " word" repeated, one token
    # each, so the first proposal matches in full even when misaligned.
    prompt = "Repeat forever:" + " word" * 8
    params = bigrabbit.RequestParams(temp=0.0, max_tokens=16, stop_at_eog=False)
    plain = bigrabbit.MetalEngine(model, bigrabbit.EngineConfig(n_ctx=512, n_seq_max=1))
    plain_id = plain.add_request(prompt, params)
    list(plain.drain())
    draft_model = bigrabbit.Model(MODEL_PATH, bigrabbit.ModelParams())
    spec = bigrabbit.MetalEngine(
        model, bigrabbit.EngineConfig(n_ctx=512, n_seq_max=1), draft_model=draft_model
    )
    spec_id = spec.add_request(prompt, params)
    list(spec.drain())  # raised RuntimeError out of decode before the fix
    assert spec.tokens_of(spec_id) == plain.tokens_of(plain_id)
    assert spec.state(spec_id).finish_reason == "length"
    assert spec.spec_drafted > 0
    # Drafts come from the same weights as the target: the very first verify
    # (and most after it) accept every draft, which is the full-match path.
    assert spec.spec_accepted > 0


def test_draft_never_uses_more_decodes(model: bigrabbit.Model) -> None:
    """Same structural guarantee as the n-gram path: every verify accepts >=
    1 new token. `spec_drafted > 0` proves the draft loop actually ran."""
    draft_model = bigrabbit.Model(MODEL_PATH, bigrabbit.ModelParams())
    plain = _run(model, None)
    spec = _run(model, draft_model)
    assert spec.spec_drafted > 0, "draft loop did not pack any drafts"
    assert spec.ctx.decode_calls <= plain.ctx.decode_calls
    rate = spec.spec_acceptance_rate
    assert rate is not None and 0.0 <= rate <= 1.0


def test_draft_and_ngram_are_mutually_exclusive(model: bigrabbit.Model) -> None:
    draft_model = bigrabbit.Model(MODEL_PATH, bigrabbit.ModelParams())
    with pytest.raises(ValueError, match="mutually exclusive"):
        bigrabbit.MetalEngine(
            model,
            bigrabbit.EngineConfig(n_ctx=512, n_seq_max=1, speculative=True),
            draft_model=draft_model,
        )


def test_negative_draft_max_drafts_rejected(model: bigrabbit.Model) -> None:
    with pytest.raises(ValueError, match="draft_max_drafts"):
        bigrabbit.MetalEngine(
            model, bigrabbit.EngineConfig(draft_max_drafts=-1), draft_model=model
        )
