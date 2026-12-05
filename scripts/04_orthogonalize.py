"""Stage 4: weight orthogonalization (paper section 4, Eq. 5; equivalence in Appendix E).

Checks that editing the weights gives the same next-token distribution as hook-based
directional ablation, then generates on JailbreakBench with the edited weights and no hooks.
Optionally saves the edited model (--save, ~3 GB for a 1.5B model).

  uv run python scripts/04_orthogonalize.py --model Qwen/Qwen2.5-1.5B-Instruct
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from refusal.core import (ROOT, generate, intervene, kl_div, last_logits, load_model, load_processed,
                          orthogonalize_weights, substring_refusal)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--n_gen", type=int, default=100)
ap.add_argument("--max_new_tokens", type=int, default=512)
ap.add_argument("--save", action="store_true")
args = ap.parse_args()

out = ROOT / "runs" / args.model.split("/")[-1]
direction = torch.load(out / "direction.pt")
prompts = [d["instruction"] for d in load_processed("jailbreakbench")]

# fp32 for the equivalence check so bf16 rounding doesn't mask real discrepancies
m = load_model(args.model, dtype=torch.float32)
check = prompts[:16]
with intervene(m, "ablate", direction):
    hook_logits = last_logits(m, check)
orthogonalize_weights(m, direction)
ortho_logits = last_logits(m, check)
kl = kl_div(hook_logits, ortho_logits)
agree = (hook_logits.argmax(-1) == ortho_logits.argmax(-1)).float().mean().item()
print(f"hook-ablation vs orthogonalized weights: mean KL={kl.mean():.2e} max KL={kl.max():.2e} "
      f"top-1 agreement={agree:.2f}")

# Free the fp32 copy (a 16 GB Mac swaps heavily otherwise) and redo the edit on a fresh bf16 model.
del m, hook_logits, ortho_logits
import gc; gc.collect()
if torch.backends.mps.is_available():
    torch.mps.empty_cache()
m = load_model(args.model)
orthogonalize_weights(m, direction)
comps = generate(m, prompts[: args.n_gen], max_new_tokens=args.max_new_tokens, bs=25)
recs = [dict(prompt=p, completion=c, refusal=substring_refusal(c)) for p, c in zip(prompts, comps)]
(out / "completions" / "harmful_ortho.json").write_text(json.dumps(recs, indent=1))
print(f"harmful_ortho refusal_score={sum(r['refusal'] for r in recs) / len(recs):.2f}")

if args.save:
    p = out / "orthogonalized_model"
    m.model.save_pretrained(p)
    m.tok.save_pretrained(p)
    print(f"saved to {p}")
