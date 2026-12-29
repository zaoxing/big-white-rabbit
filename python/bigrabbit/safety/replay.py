# Ported from BigRabbit (python/bigrabbit/safety/replay.py, Apache-2.0); see NOTICE.
"""Map a SafeServe replay plan to the same tool results in the follow-up prompt."""
from __future__ import annotations

from safeserve import Role


def union_intervals(ranges):
    """Merge overlapping or touching half-open ranges, in order."""
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [tuple(r) for r in merged]


def plan_edits(ctx, images):
    action = ctx.proposal
    pages = action.attributed_pages
    derived = ctx.processor.derived_pages(ctx.state, pages)
    plan = ctx.executor.plan_replay(ctx.state, ctx.prompt_len, pages, derived_pages=derived,
                                    flagged_tokens=action.flagged_tokens)
    # Follow-ups can add turns or move the original absolute token positions.
    # Carry only offsets within tool results and the replacement token IDs.
    spans = plan.replaced_spans
    if not spans:
        return []
    placeholder = plan.role_map.units_of_role(Role.REDACTED)[0]
    replacement = plan.token_ids[placeholder.start:placeholder.end]
    # Expand images before clipping to tool results, including images that cross a role boundary.
    ranges = [(s.start, s.end) for s in spans]
    ranges.extend((a, b) for a, b in images if any(a < s.end and b > s.start for s in spans))
    units = [u for u in ctx.state.roles.units_of_role(Role.TOOL_RESPONSE) if u.source.isdigit()]
    edits = []
    for start, end in union_intervals(ranges):
        for unit in units:
            a, b = max(start, unit.start), min(end, unit.end)
            if a < b:
                edits.append((int(unit.source), unit.end - unit.start, a - unit.start, b - unit.start, replacement))
    return edits


def apply_edits(ids, spans, edits):
    """Replace the planned ranges of each tool result; None if the history changed.

    An edit names a result by its order in the prompt and carries the length it had
    when it was reviewed. A result that no longer has that length is not the one the
    user rejected an action over, so nothing is edited rather than the wrong tokens.
    """
    cuts = []
    for source, length, left, right, replacement in edits:
        if source >= len(spans) or spans[source][1] - spans[source][0] != length:
            return None
        base = spans[source][0]
        cuts.append((base + left, base + right, list(replacement)))
    out = list(ids)
    for start, end, replacement in sorted(cuts, key=lambda c: c[:2], reverse=True):
        out[start:end] = replacement
    return out
