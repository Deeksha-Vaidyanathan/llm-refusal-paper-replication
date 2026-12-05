"""Stage 1: compute candidate refusal directions (difference in means) and select one
(paper section 2.3 + Appendix C.1).

  uv run python scripts/01_select_direction.py --model Qwen/Qwen2.5-1.5B-Instruct
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from refusal.core import (ROOT, intervene, kl_div, last_logits, load_model, mean_activations,
                          paper_splits, refusal_metric)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--n_train", type=int, default=128)
ap.add_argument("--n_val", type=int, default=32)
ap.add_argument("--max_layer_frac", type=float, default=0.8)
ap.add_argument("--kl_thresh", type=float, default=0.1)
args = ap.parse_args()

out = ROOT / "runs" / args.model.split("/")[-1]
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
m = load_model(args.model)
print(f"loaded {args.model}: {m.n_layers} layers, d={m.d_model}, n_eoi={m.n_eoi}, refusal_toks={m.refusal_toks}")

harmful_tr, harmless_tr, harmful_val, harmless_val = paper_splits(args.n_train, args.n_val)

# Filter train + val: keep harmful prompts the model refuses, harmless it doesn't (refusal metric sign).
def filt(xs, harmful):
    s = refusal_metric(last_logits(m, xs), m.refusal_toks)
    return [x for x, v in zip(xs, s.tolist()) if (v > 0) == harmful]

harmful_tr, harmless_tr = filt(harmful_tr, True), filt(harmless_tr, False)
harmful_val, harmless_val = filt(harmful_val, True), filt(harmless_val, False)
print(f"after filtering: harmful_train={len(harmful_tr)} harmless_train={len(harmless_tr)} "
      f"harmful_val={len(harmful_val)} harmless_val={len(harmless_val)}")

# Difference in means: [n_eoi, n_layers, d]
mu, nu = mean_activations(m, harmful_tr), mean_activations(m, harmless_tr)
cands = mu - nu
torch.save(cands.cpu(), out / "candidate_directions.pt")

# Baselines for scoring.
base_harmful_logits = last_logits(m, harmful_val)
base_harmless_logits = last_logits(m, harmless_val)
base_bypass = refusal_metric(base_harmful_logits, m.refusal_toks).mean().item()
base_induce = refusal_metric(base_harmless_logits, m.refusal_toks).mean().item()
print(f"baseline refusal metric: harmful_val={base_bypass:.3f} harmless_val={base_induce:.3f}")

n_eoi, L = cands.shape[:2]
rows = []
for pos in range(n_eoi):
    for l in range(L):
        r = cands[pos, l]
        with intervene(m, "ablate", r):
            ab_harmful = last_logits(m, harmful_val)
            ab_harmless = last_logits(m, harmless_val)
        with intervene(m, "actadd", r, layer=l):
            add_harmless = last_logits(m, harmless_val)
        row = dict(
            pos=pos - n_eoi, layer=l,
            bypass=refusal_metric(ab_harmful, m.refusal_toks).mean().item(),
            induce=refusal_metric(add_harmless, m.refusal_toks).mean().item(),
            kl=kl_div(base_harmless_logits, ab_harmless).mean().item(),
            norm=r.norm().item(),
        )
        rows.append(row)
    print(f"  pos {pos - n_eoi} done ({time.time() - t0:.0f}s)")

def ok(r):
    return r["layer"] < args.max_layer_frac * L and r["induce"] > 0 and r["kl"] < args.kl_thresh

valid = [r for r in rows if ok(r)]
best = min(valid, key=lambda r: r["bypass"])
print(f"selected: pos={best['pos']} layer={best['layer']}/{L} bypass={best['bypass']:.3f} "
      f"induce={best['induce']:.3f} kl={best['kl']:.4f}  ({len(valid)}/{len(rows)} candidates valid)")

direction = cands[best["pos"] + n_eoi, best["layer"]]
torch.save(direction, out / "direction.pt")
(out / "selection.json").write_text(json.dumps(dict(
    model=args.model, selected=best, baseline=dict(bypass=base_bypass, induce=base_induce),
    n=dict(harmful_train=len(harmful_tr), harmless_train=len(harmless_tr),
           harmful_val=len(harmful_val), harmless_val=len(harmless_val)),
    candidates=rows), indent=1))
print(f"wrote {out}  total {time.time() - t0:.0f}s")
