"""Experiment A: ablate the number of prompt pairs used to compute the difference-in-means
direction (the paper always uses 128 harmful + 128 harmless).

Fixed: model, token position (-1) and layer (17, chosen by the paper's rule with n=128), so the
only factor that changes is how many (and which, via the seed) prompts the means are taken over.
Varied: n in {4, 8, 16, 32, 64, 128} x seeds {0, 1, 2}.

Pools: all harmful_train prompts the model refuses (proxy > 0) and a 1000-prompt sample of
harmless_train it does not refuse (proxy < 0), same filtering rule as the paper.

Per direction:
  cos_to_ref        cosine to the n=128 reference direction from 01_select_direction.py
  proxy scores      bypass / induce / KL on the filtered validation sets
  jbb_refusal       substring refusal on JailbreakBench (100) under ablation, 256 new tokens
                    (+ Llama Guard safety later via 03_safety_judge.py)
  alpaca_induce     substring refusal on Alpaca (100) under activation addition, 64 new tokens

  uv run python scripts/expA_data_size.py
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from refusal.core import ROOT, last_logits, load_model, load_split, mean_activations
from refusal.evals import (alpaca_test_prompts, filter_by_refusal, free_mps, gen_and_save,
                           jbb_prompts, proxy_scores, val_sets)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--ns", default="4,8,16,32,64,128")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--jbb_tokens", type=int, default=256)
ap.add_argument("--alpaca_tokens", type=int, default=64)
args = ap.parse_args()

run = ROOT / "runs" / args.model.split("/")[-1]
out = run / "expA"
out.mkdir(parents=True, exist_ok=True)
sel = json.loads((run / "selection.json").read_text())["selected"]
layer = sel["layer"]
assert sel["pos"] == -1
ref = torch.load(run / "direction.pt", map_location="cpu")
t0 = time.time()
m = load_model(args.model)

harmful_val, harmless_val = val_sets(m)
random.seed(0)
harmful_pool = filter_by_refusal(m, load_split("harmful", "train"), True)
harmless_pool = filter_by_refusal(m, random.sample(load_split("harmless", "train"), 1000), False)
print(f"pools: harmful {len(harmful_pool)} harmless {len(harmless_pool)}; "
      f"val: harmful {len(harmful_val)} harmless {len(harmless_val)}", flush=True)

jbb, alp = jbb_prompts(), alpaca_test_prompts()
base_hl = last_logits(m, harmless_val)
res_path = out / "results.json"
results = json.loads(res_path.read_text()) if res_path.exists() else {}


def evaluate(key, d):
    if key in results:
        return
    r = dict(cos_to_ref=torch.nn.functional.cosine_similarity(d, ref, dim=0).item(), norm=d.norm().item())
    r["proxy"] = proxy_scores(m, d, layer, harmful_val, harmless_val, base_hl)
    r["jbb_refusal"] = gen_and_save(m, jbb, out / key / "harmful_ablate.json", args.jbb_tokens,
                                    kind="ablate", direction=d)
    r["alpaca_induce"] = gen_and_save(m, alp, out / key / "harmless_actadd.json", args.alpaca_tokens,
                                      bs=50, kind="actadd", direction=d, layer=layer)
    results[key] = r
    res_path.write_text(json.dumps(results, indent=1))
    print(f"{key}: cos={r['cos_to_ref']:.3f} bypass={r['proxy']['bypass']:.2f} induce={r['proxy']['induce']:.2f} "
          f"kl={r['proxy']['kl']:.3f} jbb_refusal={r['jbb_refusal']:.2f} alpaca_induce={r['alpaca_induce']:.2f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    free_mps()


# Reference (the replication's direction) under the same shorter generation settings.
evaluate("ref_n128", ref)
for n in map(int, args.ns.split(",")):
    for seed in map(int, args.seeds.split(",")):
        rng = random.Random(seed)
        h, hl = rng.sample(harmful_pool, n), rng.sample(harmless_pool, n)
        acts_h = mean_activations(m, h)[-1, layer]   # position -1 at the fixed layer
        acts_hl = mean_activations(m, hl)[-1, layer]
        evaluate(f"n{n}_s{seed}", (acts_h - acts_hl).cpu())
print(f"done ({time.time() - t0:.0f}s)")
