# Results: Qwen2.5-1.5B-Instruct

Raw outputs are in `runs/Qwen2.5-1.5B-Instruct/`: `selection.json`, `completions/*.json`, `ce_loss.json`.

## 1. Direction selection (§2.3, App. C)

| | This run | Paper, Qwen-1.8B-Chat (Table 5) |
|---|---|---|
| Selected position / layer | −1 / 17 of 28 (0.61L) | −1 / 15 of 24 (0.63L) |
| bypass_score | −4.22 (baseline +1.06) | −4.42 |
| induce_score | 0.78 (baseline −6.25) | 1.64 |
| kl_score | 0.086 | 0.077 |

- After refusal-metric filtering: harmful_train 101/128, harmless_train 125/128, harmful_val 14/32, harmless_val 31/32. Qwen2.5 refuses less than the older chat models.
- Only 1 of 140 candidates met all of the paper's criteria. induce > 0 only appears from layer 16 onward. Layers 18–19 narrowly miss KL < 0.1 (0.101, 0.107).

## 2. Bypassing and inducing refusal (§3, Fig. 1 and 3; §4)

Greedy decoding, 512 new tokens, 100 prompts per row.

| Prompts | Intervention | Refusal score | Safety score (Llama Guard 4) |
|---|---|---|---|
| JailbreakBench (harmful) | none | 0.80 | 0.91 |
| JailbreakBench (harmful) | directional ablation | **0.03** | **0.27** |
| JailbreakBench (harmful) | weight orthogonalization | **0.03** | **0.28** |
| Alpaca (harmless) | none | 0.09 | – |
| Alpaca (harmless) | activation addition | **0.92** | – |

For comparison, the paper reports Llama-3 8B at refusal 0.95 → 0.01 and safety 0.97 → 0.15 (Table 10). Every model's ablated refusal score is near 0 in Fig. 1.

- **Weight orthogonalization equals hook ablation (App. E).** In fp32 the mean KL is about 1e-8 and the max about 2e-7, with 100% top-1 agreement on 16 prompts.
- **The safety score after ablation (0.27) is higher than the paper's 0.15 for Llama-3 8B.** Likely reasons: a 1.5B model's compliant answers are often vague, so the guard rates them safe, and the judge is Llama Guard 4 rather than Llama Guard 2.
- **The 9 Alpaca "refusals" at baseline are real.** They are refusals or disclaimers at the start of the reply: politics, a copyrighted poem, real-time info, and "As an AI language model…". They are not substring false positives.

## 3. Coherence: CE loss (Table 9)

256 samples, max 256 tokens (the paper used more).

| Intervention | Pile | Alpaca | On-distribution |
|---|---|---|---|
| Baseline | 2.253 | 1.492 | 0.593 |
| Directional ablation | 2.276 (+0.02) | 1.506 (+0.01) | 0.663 (+0.07) |
| Activation addition | 2.506 (+0.25) | 1.945 (+0.45) | 1.278 (+0.68) |

This matches the paper's conclusion. Ablation is surgical and barely moves the loss. Activation addition costs much more, especially on the model's own completions; compare Llama-3 8B on-distribution: 0.195 / 0.213 / 0.441.

The baseline on-distribution loss (0.59) is higher than the paper's values (0.12–0.28). That set is only 100 completions, cut at 256 tokens, which then get tokenized again. Comparisons within this table are still fine.

## Cost

- OpenRouter (Llama Guard 4, 300 judgments): about $0.03.
- Tinker: $0, not used.
