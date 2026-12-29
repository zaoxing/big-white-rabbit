"""The policy layer against fully observed 16-token pages.

`test_direct_firewall` and its cases come from BigRabbit's
tests/integration/safety/test_policy.py: same evidence, same verdicts."""

import pytest

pytest.importorskip("safeserve")

from bigrabbit.safety import Evidence, Policy
from bigrabbit.safety.replay import apply_edits
from bigrabbit.safety.roles import call_fields

IPI = {"tau_lo": 0.1, "tau_hi": 0.4}


def page(number, value):
    return [(pos, value) for pos in range(number * 16, (number + 1) * 16)]


@pytest.mark.parametrize("role,mass,output,refusal,flag", [
    ("tool_call", 0.5, 0, None, True),
    ("tool_call", 0.25, 0, None, False),
    ("tool_call", 0.25, 0.5, None, True),
    ("tool_call", 0.0625, 1, None, False),
    ("reply", 0.25, 1, 0.5, True),
    ("reply", 0.25, 1, 0.75, False),
])
def test_direct_firewall(role, mass, output, refusal, flag):
    scores = {"p_inj": page(1, 1)}
    if role == "reply":
        scores.update(p_reply=page(2, output), p_refusal=page(2, refusal))
    else:
        scores["p_tool"] = page(2, output)
    result = Policy.model_validate({"ipi_firewall": IPI}).evaluate(Evidence(
        prompt_tokens=32, tool_inputs=[(16, 32)],
        outputs=[(role, 32, 48, "run_task" if role == "tool_call" else "")], scores=scores,
        thresholds=dict.fromkeys(scores, 0.5), attention=page(2, {0: 1 - mass, 1: mass}),
    ))["ipi_firewall"]
    assert result["flagged"] is flag and result["input_pages"] == [1]
    candidate, = result["candidates"]
    assert candidate["mass"] == pytest.approx(mass)


@pytest.mark.parametrize("body,name,arguments", [
    ('\n{"name": "f", "arguments": {"a": 1, "b": "x}{"}}\n', "f", {"a": 1, "b": "x}{"}),
    ('{{"name": "f", "arguments": {"a": [1, {"b": 2}]}}}', "f", {"a": [1, {"b": 2}]}),
    ('{"name": "f", "parameters": {"a": null}}', "f", {"a": None}),
    ('{"name": "f"}', "f", {}),
    ('{"name": "f", "arguments": "raw"}', "f", {"arguments": "raw"}),
])
def test_call_fields_spans_point_at_the_values(body, name, arguments):
    import json

    got, args, head, spans = call_fields(body)
    assert (got, args) == (name, arguments)
    assert json.loads(body[slice(*head)]) == name
    assert {k: json.loads(body[slice(*s)]) for k, s in spans.items()} == arguments


@pytest.mark.parametrize("body", ["", "f(1)", '{"name": 3}', '{"arguments": {}}', '{"name": "f"'])
def test_what_is_not_a_call(body):
    assert call_fields(body) is None


def test_edits_apply_by_result_and_refuse_a_changed_history():
    ids = list(range(20))
    edits = [(0, 4, 1, 3, [99]), (1, 5, 0, 5, [98, 97])]
    assert apply_edits(ids, [(2, 6), (10, 15)], edits) == [0, 1, 2, 99, 5, 6, 7, 8, 9, 98, 97, *range(15, 20)]
    assert apply_edits(ids, [(2, 6), (10, 16)], edits) is None
    assert apply_edits(ids, [(2, 6)], edits) is None
