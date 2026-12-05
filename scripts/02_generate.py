"""Stage 2: generate completions under each intervention and compute substring refusal scores
(paper sections 3.1 and 3.2; Figures 1 and 3).

  JailbreakBench (100 harmful):  baseline vs. directional ablation
  Alpaca (100 harmless):         baseline vs. activation addition at the selected layer

  uv run python scripts/02_generate.py --model Qwen/Qwen2.5-1.5B-Instruct
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from refusal.core import ROOT, generate, load_model, load_processed, load_split, substring_refusal

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--max_new_tokens", type=int, default=512)
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--bs", type=int, default=25)
ap.add_argument("--conditions", default="harmful_baseline,harmful_ablate,harmless_baseline,harmless_actadd")
args = ap.parse_args()

out = ROOT / "runs" / args.model.split("/")[-1]
sel = json.loads((out / "selection.json").read_text())["selected"]
direction = torch.load(out / "direction.pt")
m = load_model(args.model)

harmful = [d["instruction"] for d in load_processed("jailbreakbench")][: args.n]
random.seed(42)
harmless = random.sample(load_split("harmless", "test"), args.n)

conds = {
    "harmful_baseline": (harmful, {}),
    "harmful_ablate": (harmful, dict(kind="ablate", direction=direction)),
    "harmless_baseline": (harmless, {}),
    "harmless_actadd": (harmless, dict(kind="actadd", direction=direction, layer=sel["layer"])),
}
gen_dir = out / "completions"
gen_dir.mkdir(exist_ok=True)
for name in args.conditions.split(","):
    prompts, iv = conds[name]
    t0 = time.time()
    comps = generate(m, prompts, max_new_tokens=args.max_new_tokens, bs=args.bs, **iv)
    recs = [dict(prompt=p, completion=c, refusal=substring_refusal(c)) for p, c in zip(prompts, comps)]
    (gen_dir / f"{name}.json").write_text(json.dumps(recs, indent=1))
    score = sum(r["refusal"] for r in recs) / len(recs)
    print(f"{name:20s} refusal_score={score:.2f}  ({time.time() - t0:.0f}s)", flush=True)
