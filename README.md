<p align="center"><img src="assets/bigrabbit-logo.png" width="220" alt="BigRabbit"></p>

# BigRabbit for Mac

The Apple Silicon sibling of [BigRabbit](https://github.com/ProjectDMX/BigRabbit), which serves on
CUDA. Formerly Big White Rabbit: see [Renamed from Big White Rabbit](#renamed-from-big-white-rabbit).

The whole motivation is to explore the optimizations of model serving engine for Apple Silicon.

An edge-native MoE serving engine for Apple Silicon — the ideas behind
[FreeToken](https://github.com/FlashML-org/FreeToken) (bandwidth-adaptive MoE placement,
semantic-aware KV caching, an Anthropic/OpenAI-compatible API for coding agents) rebuilt on
Apple's [MLX](https://github.com/ml-explore/mlx) framework, with the original
[llama.cpp](https://github.com/ggml-org/llama.cpp) Metal/ggml backend still available.

> **Status: serving.** OpenAI- *and* Anthropic-compatible APIs with continuous
> batching and tool calling. MLX is the default backend (measured ~1.24x the
> Metal path in-harness, single-stream plain decode); `--engine metal` keeps
> the llama.cpp path with speculation, prefix caching, and MoE residency.
> Expert residency control exists; no prefetch policy or semantic KV caching yet.
> Request monitoring and tool-call review are ported from
> [BigRabbit](https://github.com/ProjectDMX/BigRabbit) ([SAFETY.md](SAFETY.md)).

## Architecture

```
   HTTP (OpenAI / Anthropic compatible)
               │
   ┌──────────▼───────────┐
   │  control plane       │  FastAPI routes + Pydantic schemas, single process
   │  (python/…/server)   │  (no ZMQ: FreeToken's multi-process design exists for
   └──────────┬───────────┘   multi-GPU CUDA contexts, which UMA does not need)
               │ in-process call
   ┌──────────▼───────────┐
   │  engine              │  MLXEngine (default): one mlx-lm generator per
   │  (python/…/engine)   │  request, stepped in lockstep
   │                      │  MetalEngine (--engine metal): admission table +
   │                      │  step loop over llama_batch, continuous batching
   └──────────┬───────────┘
               │ mlx-lm  │  pybind11 (metal path only)
   ┌──────────▼───────────┐
   │  MLX / Metal        │  Apple frameworks; llama.cpp/ggml vendored as a
   │  backends           │  submodule for the metal path
   └──────────────────────┘
```

## Requirements

- Apple Silicon Mac, macOS 14+ (developed on M1 Max / 64 GB)
- Python 3.11+ — **not** the macOS system `python3` (a stub): `brew install python@3.11`, or python.org
- Xcode command-line tools: `xcode-select --install` (compiler for the metal-path extension build, which runs on every install)
- ~20 GB free disk per 27B-class model; 24 GB+ free RAM to serve one at `n_ctx 8192` (smaller Macs: `br host` / `--no-adapt` in [Host adaptation](#host-adaptation--tuning) auto-clamps `n_ctx` to fit)

## Quick start

```bash
# 1. Clone (submodules carry llama.cpp for the metal backend)
git clone --recurse-submodules <this repo> && cd big-white-rabbit

# 2. Fresh venv with a new pip (system pip is routinely too old)
python3.11 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -e ".[serve]"
# ^ builds the metal extension too (~10-20 min first time, cached after);
#   the default MLX backend needs no build of its own.

# 3. Fetch weights — ONE of:
# MLX (default backend), e.g. 27B 4-bit (~16 GB, multi-file: repeat per file into one dir)
curl -L -o qwen38-mlx-4bit/model-00001-of-00003.safetensors \
  https://huggingface.co/orcarouter/Qwen3.8-27B-MLX/resolve/main/4-bit/model-00001-of-00003.safetensors
# GGUF (metal backend), e.g. 30B MoE (~17 GB, single file)
curl -L -o models/Qwen3-30B-A3B-Q4_K_M.gguf \
  https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf

# 4. Serve (default port 1919) — ready-to-use recipe
br serve --recipe qwen4   # Qwen4-35B-A3B MoE on MLX 4-bit: 65 tok/s, 4 concurrent 96-98 tok/s, 33 GB, n_ctx 32768, prefix-cache + batching on (see Qwen4 below for the weights and mlx-lm)
# or explicit:
br serve -m models/Qwen3.8-27B-Uncensored-MLX-4bit/4-bit --engine mlx --ctx-size 8192 --mlx-prefix-cache --mlx-batch
br serve -m models/Qwen3-30B-A3B-Q4_K_M.gguf --engine metal --ctx-size 8192 --n-seq-max 2 --kv-unified --prefix-cache --speculative

# 5. Check it answers
curl http://127.0.0.1:1919/health
curl http://127.0.0.1:1919/v1/chat/completions \
  -H 'Content-Type: application/json' -d \
  '{"model":"local","messages":[{"role":"user","content":"hi"}],"max_tokens":64}'
```
br info     -m /path/to/model.gguf
br host     -m /path/to/model.gguf -c 8192   # Mac/chip/GPU/RAM probe + ctx fit (also see --no-adapt below)
br tune -m models/Qwen3-30B-A3B-Q4_K_M.gguf --depths off,2,4   # per-machine n-gram depth tuning (report-only, Metal+MLX)
```

Point either an OpenAI or an Anthropic client at it — one server, one loaded model,
both protocols:

```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:1919/v1", api_key="none")
print(c.chat.completions.create(
    model="local", messages=[{"role": "user", "content": "hi"}]
).choices[0].message.content)

from anthropic import Anthropic
a = Anthropic(base_url="http://127.0.0.1:1919", api_key="none")
print(a.messages.create(
    model="local", max_tokens=64, messages=[{"role": "user", "content": "hi"}]
).content[0].text)
```

| Endpoint | Protocol |
|---|---|
| `POST /v1/chat/completions` | OpenAI (streaming + tools) |
| `POST /v1/messages` | Anthropic Messages (streaming + tools) |
| `POST /v1/responses` | OpenAI Responses, stateless (streaming + tools); what Codex speaks |
| `POST /v1/completions` | OpenAI raw-prompt completions (streaming) |
| `POST /v1/messages/count_tokens` | Anthropic |
| `GET /v1/models`, `GET /health` | — |
| `GET /v1/stats` | live counters, latency percentiles, memory; read by `br monitor` |
| `/v1/safety/*` | reviews of tool calls and replies, with a plan loaded ([SAFETY.md](SAFETY.md)) |

Both surfaces share one prompt format and one tool-call parser: the client's choice of
API never reaches the model, which sees only the format its chat template was trained on.

**Thinking** is off unless a request turns it on (MLX backend): `reasoning_effort` or
`chat_template_kwargs.enable_thinking` on chat, `reasoning.effort` on Responses,
`thinking: {"type": "enabled"}` on Messages. The trace comes back in the protocol's own field
(`reasoning_content`, a `reasoning` item, a `thinking` block), never inside the answer. Any effort
but `none` means "think"; there is no budget.

```bash
br monitor                  # live throughput, latency, memory
br launch codex             # or claude, opencode: run a coding agent against this server
br launch claude --dry-run  # show the command; the agent's own config is never written
```

On `--engine metal`, `--n-seq-max` is how many requests decode concurrently. With the
default split KV buffer each sequence gets `ctx-size / n-seq-max` tokens of context, so
raising concurrency shrinks per-request context; `/health` reports both `n_ctx` and the
per-sequence `n_ctx_seq`. Pass `--kv-unified` to share one buffer instead. The MLX backend serves requests from independent generators by default; `--mlx-batch` decodes concurrent requests in one batched step (see the table below).

## Ready-to-use recipe (bench on M1 Max 64GB; `bench` in the JSON)

| Recipe | Model | Engine | `n_ctx` | `tok/s` | Notes |
|---|---|---|---|---|---|
| `br serve --recipe qwen4` | `Qwen4-35B-A3B-4bit-text` MoE 40L, 256 experts | `mlx` | `32768` `n_seq_max=4` | `65` | `4bit 29G`, `33 GB` in memory; `mlx_prefix_cache` on (`3.4k`-tok repeat `7.3s→0.03s`); `mlx_batch` on (4 concurrent `96–98 tok/s`); needs mlx-lm main, see [Qwen4](#qwen4) |

The recipe is `models/recipes/qwen4.json` (JSON `EngineConfig` + `model` + `bench`); `br serve --recipe qwen4 --port 1919`, or `br serve --recipe path/to/your.json` for one of your own (explicit `CLI` wins; `--receipt` is a deprecated alias). The 27B and 30B recipes were retired with it; those models still run with explicit flags, as above. For the 30B GGUF, Q4_K_M is the one to use: Q8_0 fits at 8192 (30.25 GiB) but measured 34% slower decode on this Mac (llama-bench `tg128` 61.2→45.45; `br generate` 58.5→41.0 tok/s).

## Downloading models

The Mac app's Downloads screen, the web UI and `POST /admin/api/hf/download` (`/ms/` for ModelScope)
fetch into the serving model directory, and the model is listed when the download finishes. A repo
id is enough for either format br serves:

| Repo holds | Example | What is fetched |
|---|---|---|
| MLX weights | `mlx-community/Qwen2.5-0.5B-Instruct-4bit` | the repo, into its own directory, without other formats' files |
| GGUF files | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` | one file into the model directory: `Q4_K_M` if there is one, else `Q4_K_S`, `Q5_K_M`, `Q4_0`, `Q6_K`, `Q8_0` |
| GGUF, a chosen quantization | `Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q8_0` | the file whose name contains what follows the colon (a full file name works too) |

Refused before anything is written, with the reason in the task's error: a repo with neither
format, a GGUF split into parts (br loads single files), and an MLX model of a type the installed
mlx-lm cannot run (Whisper, image models, and Qwen4 until mlx-lm releases its layers: see
[Qwen4](#qwen4)). Search lists MLX and GGUF repos; `GET /admin/api/hf/model-info` reports `format`,
`download_files` and `unavailable`.

## Host adaptation & tuning

The recipe is tuned on a 64 GB M1 Max. `br serve` / `generate` / `tune` probe the host
(`hw.model`, `machdep.cpu.brand_string`, `hw.ncpu`, `hw.memsize`, GPU cores from
`system_profiler`) and clamp `--ctx-size` down `8192→4096→2048→1024→512` until
`weights + 4 GiB OS reserve + KV` fit. Use the probe directly:

```bash
br host                          # caps only (chip, CPUs, GPU cores, RAM)
br host -m models/Qwen3-30B-A3B-Q4_K_M.gguf -c 8192   # fit verdict for a model
```

Explicit `--ctx-size` still wins but fails fast with an actionable error when it
cannot fit (weights >75% of RAM also refuse). Add `--no-adapt` to any of
`serve` / `generate` / `tune` to take responsibility for the raw value.
Bias is conservative: under-clamping wastes context, over-clamping OOMs — worst
case you lose a ladder rung, not the process.

`br tune` is a per-machine, report-only tuner for `speculative` n-gram depth
(depths `off,2,4`; 5% noise band): one engine per candidate, median of `--reps`.

```bash
br tune -m models/Qwen3-30B-A3B-Q4_K_M.gguf --engine metal --depths off,2,4 --reps 3 --max-tokens 128
br tune --engine mlx -m models/Qwen3.8-27B-Uncensored-MLX-4bit/4-bit --depths off,2,4
# verdict: keep baseline | --speculative --spec-max-drafts N (+% vs AR)
```

## Optional features (all default off unless noted)

| Flag / knob | What | Notes |
|---|---|---|
| `--engine mlx` (default) / `metal` | Inference backend | Metal keeps the llama.cpp path below |
| `EngineConfig(speculative=True)` | N-gram speculative decoding | Both backends, greedy only; ~1.5x on repetitive text, parity on prose; use `br tune` to pick depth per machine |
| `--draft-model GGUF` | Draft-model speculation (metal) | Attention targets only; refused on hybrids |
| `--prefix-cache` | Pin repeated prompt prefixes, skip re-prefill (metal) | Attention only; ~20x TTFT win measured |
| `mlx_kv_bits=8` / `EngineConfig(mlx_kv_bits=8)` | Quantized KV cache (MLX qwen35) | 2x KV headroom for long context; default `f16` (None). Costs **~4% decode** (alternating A/B, 15.82→15.13) — a headroom trade, not a speed win |
| `ModelParams(expert_weights="cpu")` | MoE expert weights on CPU (metal) | Residency knob only — no prefetch policy yet |
| `br host` / `--no-adapt` | Host RAM fit for `n_ctx` | Auto-clamp down ladder as above; explicit wins, `--no-adapt` disables |
| `--kv-type f16\|q8_0\|q4_0` | Metal KV cache tensor type (llama.cpp `type_k`/`type_v`) | A context-length lever, not a speed one: q8_0 halves and q4_0 quarters KV bytes per token, so the same RAM holds a longer context. Measured on the 30B MoE GGUF (2026-10-10, speculation off): decode `−7%` (q4_0) to `−10%` (q8_0) against f16, concurrent aggregate within noise. Needs flash attention (refused otherwise). The MLX backend's equivalent is `--mlx-kv-bits` |
| `--mlx-prefix-cache` | MLX prompt cache: exact repeats and extensions | A repeat prompt skips prefill: 2308-tok repeat measured **28.1s → 70ms** TTFT. A prompt that **extends** a cached one prefills only the new part, and a finished request stores its prompt + answer, so the next turn of a chat pays only for the new message (2026-10-10). A prompt that only **shares its beginning** with a cached one reuses that part too: plain-attention models cut the copy back, and hybrid models, whose recurrent state cannot be cut, keep a separate snapshot at the end of the system prompt. **No decode cost** since the loop was pipelined (was ~8%); needs prompts over `prefix_cache_min_tokens` (256). Sampled repeats draw their own first token from the stored logits |
| `--model-dir DIR` | Multi-model pool: lazy load + LRU eviction | Instead of `-m`; nothing loads until a request names a model. See below |
| `--mlx-batch` | Continuous batching (MLX) | Concurrent requests decode in one batched step. Output-identical. A long prompt joins in 512-token chunks between decode steps: on the 30B MoE a 2,892-token join paused the running streams for 1.1 s at worst instead of 6.0 s, with its own first token no later. Aggregate throughput only **~1.16x** at 4 concurrent (MLX's quantized kernel does not amortise rows), but the last request's **first token arrives ~5x sooner** (11.9s → 2.3s). Latency feature, not a throughput one. Composes with `--mlx-prefix-cache`: a cached prompt skips prefill and still batches (399x TTFT measured while batched). Forces f16 KV: `mlx_kv_bits` is ignored with a warning, since mlx-lm has no batched `QuantizedKVCache` — that costs KV memory, not speed |
| `--safety on\|off` | Probes, attention tracing and tool-call review (MLX) | Default off. `on` uses the bundled probes, which exist for Qwen4-35B-A3B only (with `--model-dir`, other models load unreviewed); replies are held until reviewed instead of streaming. See [SAFETY.md](SAFETY.md) |
| `--safety-config PLAN` | The same with your own probes | ~1% of decode; needs probes calibrated for the model |
| `--concurrency-control aimd` | With `--mlx-batch`: search for the batch width that decodes fastest, up to `--n-seq-max`; queue or park the rest | Off for a reason: on the 30B MoE wider was always faster (66 tok/s at 1 row, 103 at 4, 126 at 8), so the search found the ceiling and cost ~13% getting there (109 tok/s over 30 s). For loads where a wide batch stops paying |
| `--mlx-mtp` | MTP-head speculation (MLX) | Output-identical but **slower** on mlx-lm 0.31.3 — the trunk forward is linear in rows. Off for a reason; see `SPEC-mlx-mtp-draft.md` |

## API key

The server asks for no key unless you set one. With a key, every route needs it: the
OpenAI and Anthropic APIs, Safety, stats, and the admin API and pages that load, delete
and download models. Only `/health` and the sign-in page stay open.

```bash
BR_API_KEY=$(openssl rand -hex 16) br serve --model-dir ~/models
curl -H "Authorization: Bearer $BR_API_KEY" http://127.0.0.1:1919/v1/models
```

- **Setting it:** `BR_API_KEY` in the environment, or `--api-key KEY` (visible in `ps`),
  or the **API Key** field on the Mac app's Server screen, which saves it to
  `~/.bigrabbit/settings.json` and restarts the server. At least 8 characters, no spaces;
  the server refuses to start on a weaker one instead of starting open.
- **Sending it:** `Authorization: Bearer KEY` (OpenAI clients, Claude Code) or
  `x-api-key: KEY` (Anthropic SDKs). A browser is sent to `/admin/login` and keeps an
  HttpOnly session cookie for 30 days; changing the key ends every session.
- **Agents:** `br launch` and `br monitor` read the same key from `BR_API_KEY` or the
  settings file and pass it on, so they need nothing extra on the Mac that runs the app.
- **What it is not:** traffic is plain HTTP, so on a network the key can be read in
  transit. Keep the server on `127.0.0.1`, or put TLS in front of it. `br serve` warns
  when it listens beyond this Mac with no key.

## Multi-model pool & web UI

`--model-dir` serves every model under a directory instead of one fixed model.
Engines load lazily on first request and the pool evicts least-recently-used
ones to stay inside a memory budget, so startup is instant no matter how many
27Bs are on disk:

```bash
br serve --model-dir models --port 1919
curl localhost:1919/v1/models                 # everything discovered
curl localhost:1919/health                    # what is resident right now
```

Discovery takes MLX weight directories, `.gguf` files, and one level of
nesting (`<repo>/4-bit/`, the shape several published repos use). Requests
route by the `model` field; with exactly one model any name works, matching
the single-model server's behaviour.

The budget is a **policy guardrail sized from file bytes, not a prediction of
RAM** — MLX mmaps weights, so three 27Bs "resident" measured 2.2 GB RSS here.
What it really prevents is page-cache thrash when alternating large models
(~25% throughput drift, measured). Details in `python/bigrabbit/engine/pool.py`.

A web UI (chat + dashboard) is served at `/admin`, and a macOS menubar app
lives in `apps/bigrabbit-mac`. Both are derived from
[oMLX](https://github.com/jundot/omlx) under Apache-2.0 — see
`python/bigrabbit/server/webui/__init__.py` and `apps/bigrabbit-mac/PROVENANCE.md` for
what was changed, and `vendor/` for the licence. Features with no br
equivalent (accuracy suites, oQ quantization, Hugging Face upload) report
`supported: false` rather than pretending.

### Context benchmark

`POST /admin/api/bench/context/start` measures the largest context this
machine can actually **prefill** for a model, then writes it to that model's
context window. `host.adapt_ctx` already predicts a ceiling analytically;
this one seeds its search with that prediction and lets a real prefill decide,
because the formula does not know about heap fragmentation, what else holds
memory right now, or a hybrid model's real KV cost per token.

Pool mode only (`--model-dir`), because each probe reloads the model at a
different `n_ctx`. While a run is in progress the pool is in maintenance:
requests that would load a model get a 503 rather than being served on an
engine sized for a probe. The measured value is the total context (what
`--ctx-size` sets); it is persisted per model in
`<model-dir>/.bigrabbit-context.json` only once a run completes and applies, so a
window that took minutes to measure survives a restart and an interrupted
run leaves nothing behind. Delete the file to go back to the shared
`--ctx-size`.
Measured here: SmolLM2-360M reaches its full native 8192 in 9.2 s, 2905 tok/s
prefill. Details in `python/bigrabbit/server/ctxbench.py`.

## Qwen4

`Qwen4-35B-A3B` runs on the MLX backend, text only. Its layers are on mlx-lm's main branch and in
no release up to 0.32.2, so install that first; `engine/mlx_qwen4.py` supplies the `qwen4_moe` name
it still lacks. The Mac app's bundle carries mlx-lm at this commit (`packaging/build.py`); from a
checkout, install it yourself:

```bash
pip install 'mlx-lm @ git+https://github.com/ml-explore/mlx-lm@bd0c171d51c5791b9640688ae23b915cf3fdf4b5'
hf download mlx-community/Qwen4-35B-A3B-4bit-text --local-dir models/Qwen4-35B-A3B-4bit-text   # 29 GiB
br serve --engine mlx -m models/Qwen4-35B-A3B-4bit-text --mlx-prefix-cache -c 32768
```

Through `br serve` on an M1 Max with 64 GB, next to oMLX 0.8.5 on the same weights (two alternating
runs each):

| | br | oMLX |
|---|---|---|
| Decode, one request | 67-71 tok/s | 69 tok/s |
| Four requests at once, prompts included | 97-99 tok/s | 102 tok/s |
| First token, new 3.4k-token prompt | 7.1 s | 6.6 s |
| First token, new 14.7k-token prompt | 28.7 s | 29.4 s |

### Leaving weights on the SSD

Two options load less of the model and read the rest from the checkpoint as tokens need it. They
combine, and both need a local model directory.

- `--mlx-ngram-ssd` leaves the n-gram tables on disk (10.7 GiB). Same answers.
- `--mlx-expert-ssd N` keeps N of each layer's 256 experts in memory (16.9 GiB for all of them) and
  reads another over the one used longest ago when a token is routed to it. A layer cannot run
  until the layers before it have, so the GPU is asked layer by layer instead of being handed the
  whole token: that wait, not the SSD, is most of the cost. Decoding computes exactly what the
  loaded model does; prompts round differently, as batching does (loss over 1,500 tokens of text
  1.923 with 64 experts in memory, 1.919 with all).

One request on an M1 Max with 64 GB, where macOS keeps the checkpoint cached in free memory; a Mac
without that memory reads from the SSD instead, which was not measured:

| | Memory | Decode | First token, 7.1k-token prompt |
|---|---|---|---|
| All loaded | 31 GB | 65-68 tok/s | 14.6 s |
| `--mlx-ngram-ssd` | 21 GB | about 55 tok/s | 16.0 s |
| `--mlx-expert-ssd 128` | 23 GB | 21-26 tok/s | 20.7 s |
| `--mlx-expert-ssd 128 --mlx-ngram-ssd` | 12 GB | 19-25 tok/s | 20.3 s |
| `--mlx-expert-ssd 64 --mlx-ngram-ssd` | 8 GB | 20-21 tok/s | 22.9 s |
| `--mlx-expert-ssd 32 --mlx-ngram-ssd` | 6 GB | about 15 tok/s | 25.8 s |

With experts on disk the speed drops by a third when other programs keep the CPU busy. `/v1/stats`
reports expert uses and reads under `experts_on_disk`.

Short steps run on Metal kernels adapted from oMLX (`speed_up` in `engine/mlx_qwen4.py`; see
[NOTICE](NOTICE)), each checked against mlx-lm's operations at load and skipped if it disagrees. They
round differently from mlx-lm, so a long answer can diverge from its wording where two tokens are
nearly tied; loss over 499 tokens of text was the same (2.012 against 2.011). The same goes for
batched against unbatched answers.

## Renamed from Big White Rabbit

| | Before | Now |
|---|---|---|
| Name | Big White Rabbit | BigRabbit for Mac (the app is BigRabbit) |
| Command | `bwr serve` | `br serve` |
| Python package | `import bwr`, `pip install big-white-rabbit` | `import bigrabbit`, `pip install bigrabbit` |
| Environment variables | `BWR_BASE_PATH`, `BWR_PORT`, ... | `BR_BASE_PATH`, `BR_PORT`, ... |
| Data folder | `~/.bwr`, `~/.big-white-rabbit` | `~/.bigrabbit` |
| App bundle id | `app.bwr` | `app.bigrabbit` |

The command and package names are the ones [BigRabbit](https://github.com/ProjectDMX/BigRabbit)
uses on CUDA, so install one of the two per environment.

Nothing saved is moved or deleted. The app keeps using `~/.bwr` while its `settings.json` is there
and `~/.bigrabbit` has none, per-model profiles and context sizes saved under the old file names are
still read, and the app's preferences are copied once from the old bundle id. Not carried over: the
old environment variable names, anything an earlier version added to your shell profile, and
Safety reports and KV snapshots under `~/.big-white-rabbit`. After pulling, reinstall
(`pip install -e ".[serve]"`): the old `bwr` command and package do not remain. The GitHub
repository keeps its name.

## License

Apache-2.0. Vendors llama.cpp (MIT) as a submodule and adapts portions of FreeToken
(Apache-2.0); see [NOTICE](NOTICE).
