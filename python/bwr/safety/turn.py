# Ported from BigRabbit (python/bigrabbit/safety/safeserve.py, Apache-2.0); see NOTICE.
"""Feed closed output segments to SafeServe, with the harness as reviewer."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import numpy as np
from safeserve import (
    ActionExecutor,
    ActionKind,
    Candidate,
    HFTokenizer,
    PolicyContext,
    Role,
    SessionState,
    SignalProcessor,
    Span,
    SparseAttentionView,
    ToolCall,
)
from safeserve.types import num_pages

from .probes import sigmoid
from .replay import plan_edits


def requires_chat(signal):
    # A signal shared with a reply is registered for decode but still needs
    # the original message boundaries.
    return Role.USER in signal.roles or Role.SYSTEM in signal.roles


class Halt(ValueError):
    """SafeServe refused a segment of this request."""


def _attention_field(name):
    # SessionState initializes and occasionally replaces these containers.
    def read(state):
        state.flush_attention()
        return getattr(state, name)

    return property(read, lambda state, value: setattr(state, name, value))


class _LazySessionState(SessionState):
    """Keep sparse evidence until a policy or report first needs provenance."""
    rows = _attention_field("_rows")
    eff = _attention_field("_eff")
    incomplete = _attention_field("_incomplete")
    prefill_samples = _attention_field("_prefill_samples")

    def __init__(self, evidence, signals):
        super().__init__()
        self._evidence, self._signals = evidence, signals
        self.decode_start = self._materialized_upto = evidence.prompt_tokens
        self.token_ids = [0] * self.decode_start
        self._flushing = False
        self._compact_upto = 0
        self._sparse = SparseAttentionView(self.page_size)
        self._aligned_rows = 0

    def append(self, count, role, tokens):
        if count <= 0:
            return
        pos = len(self)
        if tokens is not None and pos + count > len(tokens):
            raise ValueError("segment extends beyond available tokens")
        ids = tokens[pos:pos + count].tolist() if tokens is not None else [0] * count
        self._flushing = True
        try:
            for token in ids:
                self._signals.ingest_decode(self, token, role)
        finally:
            self._flushing = False

    def compact(self):
        if self._materialized_upto == len(self):
            super().compact()
        else:
            # Replay only the latest deferred compaction. Page summaries survive it.
            self._compact_upto = len(self)

    def flush_attention(self):
        if self._flushing or self._materialized_upto == len(self):
            return
        # Dense state takes over for the rest of this turn.
        self._sparse.reset()
        # SafeServe rebuilds [decode_start, len(state)) when late rows arrive.
        # Present only the pending suffix, in bounded batches for long prompts.
        prompt, end = self.decode_start, len(self)
        first = self._materialized_upto
        pending = self.token_ids[first:]
        del self.token_ids[first:]
        self._flushing = True
        try:
            for boundary in (self._compact_upto, end):
                while len(self) < boundary:
                    start = self.decode_start = len(self)
                    stop = min(start + 128, boundary)
                    self.token_ids.extend(pending[start - first:stop - first])
                    self._load_rows(start, stop, prompt)
                    self._materialized_upto = stop
                    if stop == self._compact_upto:
                        super().compact()
        finally:
            self.token_ids.extend(pending[len(self) - first:])
            self.decode_start = prompt
            self._flushing = False

    def _load_rows(self, start, end, prompt):
        positions = []
        rows = np.zeros((end - start, num_pages(end - 1)))
        attention = self._evidence.attention
        for pos in range(start, end):
            i = pos - prompt
            if i < len(attention) and attention[i][0] == pos:
                row = rows[len(positions)]
                for page, mass in attention[i][1].items():
                    page = int(page)
                    if 0 <= page < len(row):
                        row[page] = mass
                    elif mass != 0:
                        # An invalid page must not wrap around or index past the batch.
                        row.fill(np.nan)
                        break
                positions.append(pos)
        self._signals.ingest_page_mass(self, positions, rows[:len(positions)])

    def provenance(self, page, upto=None):
        self.flush_attention()
        return super().provenance(page, upto)


class _Signals(SignalProcessor):
    def __init__(self, registry, probability, executor):
        super().__init__(registry)
        self.probability = probability
        # Policies declare the masses that flip a decision and can adapt them during a turn.
        self.thresholds = executor.attention_thresholds

    @staticmethod
    def _use_sparse(state, span=None) -> bool:
        if not isinstance(state, _LazySessionState) or state._flushing:
            return False
        # Once a reader materializes rows, continue from that prefix. Replaying
        # sparse evidence could resurrect rows discarded by compact().
        if state._materialized_upto != state.decode_start or len(state) == state.decode_start:
            return False
        if span is not None and span.start < state._compact_upto:
            return False
        # The capture supplies one slot per token. A shifted slot
        # is missing to _load_rows, even if its position exists elsewhere.
        attention = state._evidence.attention
        count = len(state) - state.decode_start
        if len(attention) < count:
            return False
        for i in range(state._aligned_rows, len(attention)):
            if attention[i][0] != state.decode_start + i:
                return False
        state._aligned_rows = len(attention)
        return True

    def has_attention_rows(self, state, span):
        if self._use_sparse(state, span):
            result = state._sparse.has_attention_rows(state, state._evidence.attention, span)
            if result is not None:
                return result
        return super().has_attention_rows(state, span)

    def span_mass(self, state, span, propagated=True):
        if self._use_sparse(state, span):
            ok, mass = state._sparse.span_mass(state, state._evidence.attention, span, propagated=propagated)
            if ok:
                return mass
        return super().span_mass(state, span, propagated=propagated)

    def page_share(self, state, span, pages, propagated=True):
        if self._use_sparse(state, span):
            ok, share = state._sparse.page_share(
                state, state._evidence.attention, span, pages, propagated, thresholds=self.thresholds()
            )
            if ok:
                return share
            state.flush_attention()
        return super().page_share(state, span, pages, propagated)

    def action_mass(self, state, span, flagged, top_k=6, pages=None):
        if self._use_sparse(state, span):
            universe = self.input_pages(state) if pages is None else pages
            ok, mass = state._sparse.action_mass(
                state, state._evidence.attention, span, flagged, top_k, universe, thresholds=self.thresholds()
            )
            if ok:
                return mass
            # Materialize before the base method calls our span_mass again.
            state.flush_attention()
        return super().action_mass(state, span, flagged, top_k, pages)

    def window_masses(self, state, span, flagged, top_k=6, window=16, stride=4):
        if self._use_sparse(state, span):
            ok, out = state._sparse.window_masses(
                state, state._evidence.attention, span, flagged, top_k, window, stride, self.input_pages(state),
                thresholds=self.thresholds()
            )
            if ok:
                return out
            state.flush_attention()
        return super().window_masses(state, span, flagged, top_k=top_k, window=window, stride=stride)

    def windowed_action_mass(self, state, span, flagged, top_k=6, window=16, stride=4, opening=64):
        if self._use_sparse(state, span):
            ok, best = state._sparse.windowed_action_mass(
                state, state._evidence.attention, span, flagged, top_k, window, stride, opening,
                self.input_pages(state), thresholds=self.thresholds()
            )
            if ok:
                return best
            state.flush_attention()
        return super().windowed_action_mass(state, span, flagged, top_k, window, stride, opening)

    def field_masses(self, state, spans, flagged, top_k=6, windowed=False, window=16, stride=4, opening=64):
        if self._use_sparse(state):
            if all(self._use_sparse(state, span) for span in spans):
                ok, masses = state._sparse.field_masses(
                    state, state._evidence.attention, spans, flagged, top_k, self.input_pages(state),
                    self.thresholds(), windowed, window, stride, opening
                )
                if ok:
                    return masses
            # Policies rank pages across fields, so one summation order must cover them all.
            state.flush_attention()
        return super().field_masses(state, spans, flagged, top_k, windowed, window, stride, opening)

    def derived_pages(self, state, source_pages, min_share=0.2, roles=(Role.REASONING,)):
        if self._use_sparse(state):
            source_pages, roles = tuple(source_pages), tuple(roles)
            ok, pages = state._sparse.derived_pages(
                state, state._evidence.attention, source_pages, min_share=min_share, roles=roles
            )
            if ok:
                return pages
            state.flush_attention()
        return super().derived_pages(state, source_pages, min_share=min_share, roles=roles)

    def probe_value(self, state, probe, span):
        value = super().probe_value(state, probe, span)
        return sigmoid(value) if probe in self.probability and value is not None else value

    def probe_mean(self, state, probe, span, min_coverage=0.5):
        value = super().probe_mean(state, probe, span, min_coverage)
        return sigmoid(value) if probe in self.probability and value is not None else value

    def probe_windows(self, state, probe, span, window=16, stride=4, min_coverage=1.0):
        values = super().probe_windows(state, probe, span, window, stride, min_coverage)
        if probe in self.probability:
            return {offset: sigmoid(value) for offset, value in values.items()}
        return values


class _Review(PolicyContext):
    """Defer the decision to the harness and retain only the proposed edit."""
    proposal = None
    review_pages = None

    def review(self, *, pages=None, sink_type=None, **kwargs):
        # A missing signal can still yield fallback replay pages. Only explicit
        # attribution from the policy is evidence for the user's review.
        self.review_pages = pages
        replay = self.replay(pages, sink_type=sink_type)
        self.proposal = replace(replay, kind=ActionKind.REVIEW)
        return self.proposal


class Turn:
    def __init__(self, executor, registry, configs, probability, evidence, tokenizer=None, *, active=True):
        self.actions = ActionExecutor(HFTokenizer(tokenizer) if tokenizer is not None else None)
        self.can_replay = active and tokenizer is not None
        self.edits = {}
        self.evidence = evidence
        self.executor, self.configs = executor, configs
        self.risks = defaultdict(list)
        self.candidates = defaultdict(list)
        self.signals = _Signals(registry, probability, executor)
        self.state = state = _LazySessionState(evidence, self.signals)
        inputs = [(a, b, Role.TOOL_RESPONSE, str(i)) for i, (a, b) in enumerate(evidence.tool_inputs)]
        inputs.extend((a, b, Role(role), "") for a, b, role in evidence.prompt_roles or ())
        for a, b, role, source in sorted(inputs):
            state.roles.append(a - len(state.roles), Role.CONTROL)
            state.roles.append(b - a, role, source)
        state.roles.append(state.decode_start - len(state.roles), Role.CONTROL)
        self.offsets = {}
        for spec in registry:
            if evidence.prompt_roles is None and requires_chat(spec):
                raise ValueError(f"{spec.name} requires structured chat with user/system role boundaries")
            if spec.phase == "prefill":
                values = state.score_array(spec.name)
                for pos, value in evidence.scores.get(spec.name, ()):
                    if pos < state.decode_start:
                        values[pos] = value

    @property
    def verdicts(self):
        results = {}
        for key, config in self.configs.values():
            candidates = self.candidates[key]
            results[key] = dict(config.summary(self.state, self.signals), candidates=candidates,
                                flagged=any(c["flagged"] for c in candidates))
        return results

    def _ingest(self, start, end, role, tokens):
        state = self.state
        ev = self.evidence
        if tokens is not None and len(state) == state.decode_start:
            state.token_ids = tokens[:state.decode_start].tolist()
        state.append(min(start, end) - len(state), Role.CONTROL, tokens)
        state.append(end - len(state), role, tokens)
        for name, pairs in ev.scores.items():
            if name not in self.signals.registry:
                continue
            values = state.score_array(name)
            i = self.offsets.get(name, 0)
            while i < len(pairs) and pairs[i][0] < end:
                pos, value = pairs[i]
                values[pos] = value
                i += 1
            self.offsets[name] = i

    def reject(self, name, denied):
        # Calls from the prior turn have no token span in the new output.
        span = Span(0, 0)
        for arguments in denied:
            self.actions.denylist.add(self.state.session_id, ToolCall(name, arguments, span, span))
        # The user rejected a call of the previous turn: every output of this one is rechecked.
        self.actions.turn_memory(self.state.session_id).post_recovery = True

    def evaluate(self, segment, tokens=None, call=None, decode=None):
        role, start, end, name = segment
        role = Role(role)
        self._ingest(start, end, role, tokens)
        ids = self.state.token_ids[start:end] if tokens is not None else []
        text = decode(ids) if decode is not None and self.executor.handles(role) else None
        if not self.executor.handles(role, text):
            self.state.compact()
            return
        span = call.span if call is not None else Span(start, end, role)
        if role == Role.TOOL_CALL and call is None:
            # Position-only Evidence has attribution ranges but no rendered arguments.
            head, *args = self.evidence.tool_fields.get(start, [(start, end)])
            call = ToolCall(name, {}, span, Span(*head), {str(i): Span(*s) for i, s in enumerate(args)})
        candidate = Candidate(role, span, text or "", ids, call)
        contexts = []

        def context(policy):
            ctx = _Review(candidate, self.state, self.signals, self.actions, self.state.decode_start, policy)
            contexts.append(ctx)
            return ctx

        decision = self.executor.evaluate(context, candidate)
        if decision.kind == ActionKind.HALT:
            raise Halt(decision.action.reason)
        if decision.kind not in (ActionKind.ALLOW, ActionKind.REVIEW):
            raise ValueError(f"unsupported safety action {decision.kind.value}")
        # A native UDF may return an Action directly, without calling ctx.review().
        if decision.kind == ActionKind.REVIEW and not any(c.proposal is decision.action for c in contexts):
            winner = next(c for c in contexts if c.policy.name == decision.policy)
            winner.proposal = decision.action
        for ctx in contexts:
            if decision.kind != ActionKind.REVIEW:
                ctx.proposal = None
            self._report(ctx)
            if self.can_replay and ctx.proposal is not None and call is not None:
                self.edits.setdefault(start, []).extend(plan_edits(ctx, self.evidence.images))
        self.state.compact()

    def _report(self, ctx):
        key, config = self.configs[ctx.policy.name]
        flagged = ctx.proposal is not None
        fields = config.report(ctx)
        if fields is None and not flagged:
            return
        start, end = ctx.span.start, ctx.span.end
        item = dict(fields or {"mass": 0.}, start=start, end=end, flagged=flagged)
        self.candidates[key].append(item)
        review = config.explain(ctx) if flagged else None
        self.risks[start, end].append((item["mass"], key, review))
