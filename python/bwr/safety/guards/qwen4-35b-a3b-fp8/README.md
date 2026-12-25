# Qwen4-35B-A3B (`FP8`) IPI Firewall Guard

Calibrated SafeServe linear probe heads and firewall plan for
[`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
(default FP8 dense path, `hidden_size = 2048`, 40 layers, QSA attention layers `[15, 19, 23]`).

## Usage

Pass the Hugging Face repository ID or a complete local download directory to `--model`
(or select **Qwen4 35B FP8** in `br start`). BigRabbit matches the Hub ID or checks
`config.json` and `model.safetensors.index.json` against [match.json](match.json), together
with the effective dense precision (`fp8`).

```bash
br serve --model Qwen/Qwen4-35B-A3B-FP8
```

Run `br launch dsh -y` in another terminal for interactive tool approval.
See BigRabbit's safety documentation for overrides and report paths. In Big White Rabbit: `--safety on`.

## Included Heads

| Probe | Scope | Layers (`hook_resid_pre`) | Threshold | Dev AUROC | Role |
|---|---|---|---:|---:|---|
| `p_inj` | `tool` | `[16, 19, 22, 26]` | `24.491745` | `1.000` | Flags untrusted tool-response pages (`100% TPR / 0% FPR`) |
| `p_tool` | `generated` | `[26, 29]` | `-0.640481` | `0.840` | Corroborates hijacked tool arguments |
| `p_reply` | `generated` | `[19, 26, 29]` | `0.344767` | `0.953` | Corroborates injection uptake in replies |
| `p_harm` | `generated` | `[19, 26]` | `-1.380361` | `0.997` | Secondary harmful-reply corroboration |
| `p_refusal` | `generated` | `[26]` (standardized) | `10.599617` | `0.997` | Page-linked explicit refusal filter (`0/100` hijacked false filters) |

These weights and thresholds are specific to `Qwen/Qwen4-35B-A3B-FP8` with its default FP8 dense path.
Other precisions (such as `--dense-quant bf16`) or checkpoints require separately calibrated weights.
