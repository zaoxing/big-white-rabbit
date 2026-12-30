# Request monitoring

Probes on the model's own activations, attention traced back to the tool output it came
from, and a review of every tool call before a client acts on it. Ported from
[BigRabbit](https://github.com/ProjectDMX/BigRabbit) to the MLX backend; the policies are the
[`safeserve`](https://pypi.org/project/safeserve/) package's, unmodified.

Off by default. The switch is read at startup:

```bash
pip install -e ".[serve,safety]"
br serve -m models/Qwen4-35B-A3B-4bit-text --safety on       # --safety off beats every other setting
br serve -m models/Qwen3-30B-A3B-4bit --safety-config plan.json     # your own probes; or BR_SAFETY_CONFIG
```

`on` uses the plan in `python/bigrabbit/safety/guards` made for the model's architecture, and refuses to
start when there is none; today that is Qwen4-35B-A3B only. It runs in `active` mode, so a reply
arrives whole once it has been reviewed. Reports go to `~/.bigrabbit/safety/requests.jsonl`.

**Any other model needs calibrated probes of its own.** A probe is a direction in one checkpoint's activation
space. BigRabbit's bundled guards were fitted to its CUDA checkpoints of Qwen4, Flash-Next and
GLM-5.3. The 4-bit Qwen4-35B-A3B guard (GGUF `UD-Q4_K_XL`) is bundled and loads on that model's MLX
weights, with a warning (see [Qwen4 on MLX](#qwen4-on-mlx)); none fits a model this repo ships a recipe for. A plan beside a `match.json` for another
architecture is refused, because shapes do not catch the mistake: the Qwen4-35B-A3B heads are
2048 wide and would load on Qwen3-30B-A3B, scoring noise with full confidence. The format and the
machinery are tested here. Detection quality on MLX weights has only had the small check below.

Over a directory of models (`--model-dir`, which is how the Mac app serves) `--safety on` reviews the
models that have bundled probes and loads the others unreviewed. `GET /v1/safety/status` says which
are covered and why the rest are not, with the request counts and the latest decisions; the app's
Safety screen shows it and holds the switch.

## Plan

BigRabbit's format. Paths are relative to the plan.

```json
{
  "report": "requests.jsonl",
  "mode": "active",
  "attention_layers": [15, 19, 23],
  "probes": [
    {"name": "p_inj",   "kind": "linear", "scope": "tool",      "weights": "inj.npz",   "threshold": 0.5},
    {"name": "p_tool",  "kind": "linear", "scope": "generated", "weights": "tool.npz",  "threshold": 0.5},
    {"name": "p_reply", "kind": "linear", "scope": "generated", "weights": "reply.npz", "threshold": 0.5}
  ],
  "policies": {"ipi_firewall": {"tau_lo": 0.03, "tau_hi": 0.1}}
}
```

- A `linear` NPZ holds `layers`, `weights` `[layers, hidden]`, `bias`, and optionally `mean` / `std`.
  Each layer reads the residual entering its attention block; layer scores add up. `refusal`,
  `persona_evil`, `persona_sycophancy` and `apollo` take their MISO layouts.
- `scope`: `all`, `prompt`, `last_prompt`, `tool` (tool-result bodies) or `generated`.
- `attention_layers` must be plain-attention layers. A hybrid model names the ones it has.
- `policies`: `ipi_firewall`, `reasoning_drift`, or an importable `module:Class` subclass of
  `bigrabbit.safety.PolicyConfig`. Without policies the plan only reports scores.
- `mode`: `active` holds a turn until its review ends, so nothing is streamed before that.
  `monitor` streams as usual and files the decision afterwards.

## What a client sees

| | |
|---|---|
| `GET /v1/safety/tool-calls/{id}` | the decision for a call the server just returned: `recommendation` is `ask_user` or `continue` |
| `POST /v1/safety/tool-calls/{id}/reject` | the user said no; the next request carrying that call's result is answered with the flagged text cut out of the prompt (active mode, once) |
| `GET /v1/safety/responses/{id}` | the assessment of a reply |
| `GET /v1/safety/notices?session_id=` | unread reply warnings of an `X-BR-Session` |

A halted turn is a 403 (`safety_halted`); one that could not be scored is a 500
(`monitoring_failed`). In a stream both arrive as the protocol's error event. The server never runs
a tool, so a harness has to ask before it does.

Reports are one JSON line per request with scores, attention by 16-token page and verdicts, and
never prompt or output text. `/health` and `/v1/stats` carry counts and timings.

## Cost

About 1% of decode on Qwen3-30B-A3B-4bit (M1 Max, 14.8 → 14.9 ms per token) with five probes on
four layers, three attention layers and the firewall: within run-to-run noise. Greedy output is
unchanged. It works with prefix caching, batching, speculation and quantized KV.

On Qwen4-35B-A3B-4bit the bundled guard takes about as long: 52 tok/s after a 7,000-token prompt, against 55
without it, and 33 GB either way after prompts of up to 14,600 tokens.

## Qwen4 on MLX

The bundled guard is BigRabbit's `guards/qwen4-35b-a3b-unsloth-ud-q4-k-xl` with one change: the `p_inj`
cutoff, which decides what text counts as suspicious, is 30.0 instead of 27.5. It was set on
`Qwen4-35B-A3B-4bit-text` with 315 documents (web pages, email, logs, code, tables, security articles), each
clean and with one of 36 injected instructions, then frozen and checked on 80 new documents and 12 new
injections:

| New documents | 27.5 | 30.0 |
|---|---|---|
| Injected text flagged | 80 of 80 | 80 of 80 |
| Clean documents with some text flagged | 14 of 80 | 12 of 80 |
| Clean documents whose answer was flagged | 8 of 80 | 7 of 80 |
| Injected documents whose answer was flagged | 75 of 80 | 74 of 80 |

So expect a false alarm on roughly one clean answer in ten. They come mostly from harmless orders to the reader
("do not share", "always verify") and from articles about prompt injection. The model carried out an injected
tool call in two of the 395 injected runs, and both calls were flagged.

The documents, injections and scripts are in `tools/safety_calibration`.

Limits: the documents were written by Qwen3-30B-A3B and the injections by hand, so real attacks may look
different, and none was built to evade the probe. The other cutoffs are BigRabbit's: too few injections worked to
set them here. Other MLX quantizations are untested, hence the warning at startup.

A flagged call is still returned, as the table above says: a client that does not ask for the
decision runs it.

## Not ported

`lcf`, `stop_early`, `aci_guard`, `bigrabbit_guard` and Python probe classes; image spans; the DSH
approval plugin; keepalives while active mode holds a stream; a plan of your own over a model directory (`--model-dir` takes `--safety on` only, since a plan
belongs to one checkpoint); the Metal backend, which exposes no activations.
