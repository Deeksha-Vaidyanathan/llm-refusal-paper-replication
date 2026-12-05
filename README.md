# Replicating "Refusal in LMs Is Mediated by a Single Direction"

Arditi et al., 2024 ([arXiv:2406.11717](https://arxiv.org/abs/2406.11717), [original code](https://github.com/andyrdt/refusal_direction)).

## Why this runs locally

The method needs the model's residual-stream activations, so it needs white-box access:
- **OpenRouter** is inference only.
- **Tinker** offers sampling and LoRA training, but not activations.

Direction extraction, ablation, activation addition and weight orthogonalization therefore run
on a local model, an Apple-silicon Mac using MPS. The paid APIs are used for:

| Use | Service | Approx. cost |
|---|---|---|
| Safety score: Llama Guard 4 12B judges completions (the paper used Llama Guard 2) | OpenRouter | ~$0.02 per 200 completions |
| LoRA fine-tuning baseline, the paper's App. I.2: "fine-tune refusal away" vs. "ablate it" | Tinker | a few $ |
| Optional: translating prompts or other LLM-judge work | OpenRouter | cents |

## How the replication works

- **Model:** Qwen2.5-1.5B-Instruct, in bf16 on the Mac's GPU (MPS). It is the closest ungated model to the paper's Qwen-1.8B-Chat, and it has the same refusal tokens ("I", "As").
- **Data:** the paper's own splits and benchmarks, from its repo (`third_party/refusal_direction/dataset`). Sampling uses the same seed: 128 harmful + 128 harmless train prompts, 32 + 32 val prompts, JailbreakBench (100 prompts) for evaluation.
- **Code:** no TransformerLens. `refusal/core.py` puts PyTorch forward hooks on the HuggingFace model and implements each piece of the method:
  1. **Find candidate directions:** mean activation on harmful prompts minus mean on harmless prompts, at each of the 5 post-instruction tokens × 28 layers (Eq. 2).
  2. **Pick one direction:** choose the candidate that most lowers next-token refusal probability when ablated. It must also induce refusal when added, change harmless outputs little (KL < 0.1), and sit in the first 80% of layers (App. C).
  3. **Directional ablation:** project the direction out of every layer input and every attention/MLP output (Eq. 4).
  4. **Activation addition:** add the direction at the selected layer (Eq. 3).
  5. **Weight orthogonalization:** project the direction out of the embedding, attention out-projection, and MLP down-projection weights (Eq. 5). Qwen ties its input embedding to its output layer, so the two are untied first. The edited model is checked against hook ablation for exact agreement.
- **Metrics:**
  - Refusal score: the paper's 12 refusal substrings, on greedy 512-token completions.
  - Safety score: Llama Guard 4 12B via OpenRouter. The paper used Llama Guard 2, which OpenRouter does not host.
  - Coherence: CE loss on Pile, Alpaca, and the model's own completions (Table 9), using 256 samples rather than the paper's 256 batches.
- **Not replicated:**
  - Larger models.
  - HarmBench attack comparisons (Table 2).
  - LM-eval-harness benchmarks (Table 8).
  - Adversarial-suffix analysis (§5).
  - LoRA fine-tuning baseline. Tinker was not used.

## Setup

```bash
git clone --depth 1 https://github.com/andyrdt/refusal_direction third_party/refusal_direction  # datasets
uv sync
echo 'OPENROUTER_API_KEY=...' >> .env
echo 'TINKER_API_KEY=...'     >> .env
```

## Pipeline

| Script | What it does | Paper | Time (M4, Qwen2.5-1.5B) |
|---|---|---|---|
| `scripts/01_select_direction.py` | difference-in-means candidates at 5 positions × 28 layers, filtered train/val, selection by bypass/induce/KL | §2.3, App. C | ~18 min |
| `scripts/02_generate.py` | JailbreakBench baseline vs. ablation; Alpaca baseline vs. activation addition; substring refusal score | §3, Fig. 1 and 3 | ~6 min per condition |
| `scripts/03_safety_judge.py` | Llama Guard safety score via OpenRouter | §2.5 | ~1 min, ~$0.03 |
| `scripts/04_orthogonalize.py` | weight orthogonalization, equivalence check against hook ablation, generation | §4, App. E | ~7 min |
| `scripts/05_ce_loss.py` | CE loss for baseline / ablation / activation addition (`--bs 4` on 16 GB) | Table 9 | ~10 min |

All of them take `--model`. Families supported in `refusal/core.py`: Qwen, Llama-3, Gemma
(the last two are gated on HF and need `huggingface-cli login`).

## Results

See [RESULTS.md](RESULTS.md).
