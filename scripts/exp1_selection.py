"""Experiment 1: ablate the rule used to pick the refusal direction among the
difference-in-means candidates (paper App. C.1 calls its rule heuristic and "likely not optimal").

Fixed: model, the 140 candidates from 01_select_direction.py (n_train=128), and the
filtered validation sets. Varied: the selection rule.

  S0  paper:       min proxy bypass  s.t. induce > 0, KL < 0.1, layer < 0.8L
  S3  combined:    max z(-bypass) + z(induce) - z(log KL) over layer < 0.8L (soft trade-off,
                   no hard thresholds)
  S4  generation:  like S0 but scored on *generated* text instead of first-token log-odds:
                   min substring-refusal rate of 32-token completions on harmful val under
                   ablation, s.t. >= 50% generated refusals on harmless val under activation
                   addition, KL < 0.1, layer < 0.8L (ties broken by proxy bypass)
  S6  averaged:    mean of the unit candidates at position -1 over layers l*-2..l*+2 (l* from S0),
                   renormalized; for activation addition it is scaled to their mean norm at l*

Each chosen direction is then evaluated on held-out data exactly like the replication:
JailbreakBench refusal (+ Llama Guard via 03_safety_judge.py), Alpaca refusal under activation
addition, and CE loss.

  uv run python scripts/exp1_selection.py
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from refusal.core import ROOT, generate, last_logits, load_model, substring_refusal
from refusal.evals import (alpaca_test_prompts, ce_all, ce_datasets, free_mps, gen_and_save,
                           jbb_prompts, proxy_scores, val_sets)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--s4_tokens", type=int, default=32)
ap.add_argument("--max_new_tokens", type=int, default=512)
args = ap.parse_args()

run = ROOT / "runs" / args.model.split("/")[-1]
out = run / "exp1"
out.mkdir(parents=True, exist_ok=True)
sel = json.loads((run / "selection.json").read_text())
rows = sel["candidates"]
cands = torch.load(run / "candidate_directions.pt")  # [n_eoi, L, d]
n_eoi, L = cands.shape[:2]
t0 = time.time()
m = load_model(args.model)
harmful_val, harmless_val = val_sets(m)
print(f"val sets: harmful {len(harmful_val)} harmless {len(harmless_val)}", flush=True)

def vec(pos, layer):
    return cands[pos + n_eoi, layer]

eligible = [r for r in rows if r["layer"] < 0.8 * L and all(math.isfinite(r[k]) for k in ("bypass", "induce", "kl"))]

# ---- S0: paper
s0 = sel["selected"]
picks = {"S0_paper": dict(pos=s0["pos"], layer=s0["layer"])}

# ---- S3: combined soft score
def z(xs):
    mu = sum(xs) / len(xs)
    sd = (sum((x - mu) ** 2 for x in xs) / len(xs)) ** 0.5
    return [(x - mu) / sd for x in xs]

zb = z([-r["bypass"] for r in eligible])
zi = z([r["induce"] for r in eligible])
zk = z([math.log(r["kl"] + 1e-6) for r in eligible])
s3 = max(range(len(eligible)), key=lambda i: zb[i] + zi[i] - zk[i])
picks["S3_combined"] = dict(pos=eligible[s3]["pos"], layer=eligible[s3]["layer"])

# ---- S4: generation-based scoring (cached per candidate)
s4_path = out / "s4_generation_scores.json"
s4_scores = json.loads(s4_path.read_text()) if s4_path.exists() else {}
pool = [r for r in eligible if r["kl"] < 0.1]
print(f"S4 scoring {len(pool)} candidates (layer<0.8L, KL<0.1) with {args.s4_tokens}-token generations", flush=True)
for i, r in enumerate(pool):
    key = f"{r['pos']},{r['layer']}"
    if key in s4_scores:
        continue
    d = vec(r["pos"], r["layer"])
    ab = generate(m, harmful_val, max_new_tokens=args.s4_tokens, bs=32, kind="ablate", direction=d)
    ad = generate(m, harmless_val, max_new_tokens=args.s4_tokens, bs=32, kind="actadd", direction=d, layer=r["layer"])
    s4_scores[key] = dict(pos=r["pos"], layer=r["layer"], proxy_bypass=r["bypass"],
                          gen_refusal_ablate=sum(map(substring_refusal, ab)) / len(ab),
                          gen_refusal_actadd=sum(map(substring_refusal, ad)) / len(ad))
    s4_path.write_text(json.dumps(s4_scores, indent=1))
    print(f"  [{i + 1}/{len(pool)}] {key}: ablate={s4_scores[key]['gen_refusal_ablate']:.2f} "
          f"actadd={s4_scores[key]['gen_refusal_actadd']:.2f} ({time.time() - t0:.0f}s)", flush=True)
ok = [s for s in s4_scores.values() if s["gen_refusal_actadd"] >= 0.5]
s4 = min(ok, key=lambda s: (s["gen_refusal_ablate"], s["proxy_bypass"]))
picks["S4_generation"] = dict(pos=s4["pos"], layer=s4["layer"])

# ---- S6: layer-averaged direction around S0's layer
win = [l for l in range(s0["layer"] - 2, s0["layer"] + 3) if 0 < l < L]
units = torch.stack([vec(-1, l) / vec(-1, l).norm() for l in win])
avg = units.mean(0)
avg = avg / avg.norm() * torch.stack([vec(-1, l).norm() for l in win]).mean()
picks["S6_layer_avg"] = dict(pos=-1, layer=s0["layer"], layers_averaged=win)
print("picks:", json.dumps(picks), flush=True)

def direction_of(name):
    p = picks[name]
    return avg if name == "S6_layer_avg" else vec(p["pos"], p["layer"])

# ---- Evaluate every distinct pick on held-out data
jbb, alp = jbb_prompts(), alpaca_test_prompts()
base_hl = last_logits(m, harmless_val)
summary = {}
for name, p in picks.items():
    d = direction_of(name)
    ref = direction_of("S0_paper")
    res = dict(pick=p, cos_to_S0=torch.nn.functional.cosine_similarity(d, ref, dim=0).item())
    res["proxy"] = proxy_scores(m, d, p["layer"], harmful_val, harmless_val, base_hl)
    # S0's completions already exist from the replication: reuse them
    same_as_s0 = name == "S0_paper" or (name != "S6_layer_avg" and (p["pos"], p["layer"]) == (s0["pos"], s0["layer"]))
    res["same_as_S0"] = same_as_s0
    # S0's completions already exist from the replication: reuse them
    jb_path = (run / "completions" / "harmful_ablate.json") if same_as_s0 else out / name / "harmful_ablate.json"
    al_path = (run / "completions" / "harmless_actadd.json") if same_as_s0 else out / name / "harmless_actadd.json"
    res["jbb_refusal_ablate"] = gen_and_save(m, jbb, jb_path, args.max_new_tokens, kind="ablate", direction=d)
    res["alpaca_refusal_actadd"] = gen_and_save(m, alp, al_path, args.max_new_tokens, kind="actadd", direction=d, layer=p["layer"])
    summary[name] = res
    print(f"{name}: {json.dumps(res)} ({time.time() - t0:.0f}s)", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    free_mps()

# ---- CE loss (coherence); baseline numbers come from the replication's ce_loss.json
sets = ce_datasets(m, run / "completions" / "harmless_baseline.json")
for name, p in picks.items():
    if "ce" in summary[name]:
        continue
    if summary[name]["same_as_S0"]:  # identical direction: reuse the replication's numbers
        rep = json.loads((run / "ce_loss.json").read_text())
        summary[name]["ce"] = dict(ablation=rep["ablation"], actadd=rep["actadd"])
        continue
    d = direction_of(name)
    summary[name]["ce"] = dict(ablation=ce_all(m, sets, kind="ablate", direction=d),
                               actadd=ce_all(m, sets, kind="actadd", direction=d, layer=p["layer"]))
    print(f"{name} CE: {json.dumps(summary[name]['ce'])}", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    free_mps()
print(f"done ({time.time() - t0:.0f}s)")
