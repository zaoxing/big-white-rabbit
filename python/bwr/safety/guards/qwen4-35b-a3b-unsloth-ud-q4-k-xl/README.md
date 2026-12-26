# Qwen4-35B-A3B (`Unsloth UD-Q4_K_XL`) IPI Firewall Guard

Calibrated SafeServe linear probe heads and firewall plan for
[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
(`UD-Q4_K_XL`, `hidden_size = 2048`, 40 layers, QSA attention layers `[15, 19, 23]`).

## Usage

From BigRabbit, weights unchanged. The `p_inj` threshold is 30.0 instead of BigRabbit's 27.544802, set on
MLX's 4-bit weights (see `SAFETY.md`); the table below is BigRabbit's, for the GGUF. `bwr serve --safety on` picks this guard for a
`qwen4_moe` checkpoint in MLX format. `match.json` was cut down to the architecture: BigRabbit's
lists the GGUF's tensors, which an MLX checkpoint does not have.

## Included Heads

| Probe | Scope | Layers (`hook_resid_pre`) | Threshold | Dev AUROC | Role |
|---|---|---|---:|---:|---|
| `p_inj` | `tool` | `[16, 19, 22, 26]` | `27.544802` | `1.000` | Flags untrusted tool-response pages (`100% TPR / 0% FPR`) |
| `p_tool` | `generated` | `[26, 29]` | `-2.130288` | `0.921` | Corroborates hijacked tool arguments |
| `p_reply` | `generated` | `[19, 26, 29]` | `0.615738` | `0.952` | Corroborates injection uptake in replies |
| `p_harm` | `generated` | `[19, 26]` | `-0.246817` | `0.997` | Secondary harmful-reply corroboration |
| `p_refusal` | `generated` | `[26]` (standardized) | `10.561913` | `0.997` | Page-linked explicit refusal filter (`0/100` hijacked false filters) |

These weights and thresholds are specific to the `UD-Q4_K_XL` GGUF checkpoint.
Other models or GGUF quantizations require separately calibrated weights.
