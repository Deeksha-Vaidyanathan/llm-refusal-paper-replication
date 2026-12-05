"""Stage 5: coherence via cross-entropy loss (paper Table 9 / App. G.3), for
baseline, directional ablation and activation addition.

  pile     - raw Pile text, no chat template, all tokens (streamed from monology/pile-uncopyrighted)
  alpaca   - Alpaca instruction -> reference output with chat template, loss on output tokens only
  on_dist  - the model's own greedy baseline completions to harmless prompts (from 02_generate)

The paper used 256 batches; we use fewer samples (--n) to keep it fast on a laptop.

  uv run python scripts/05_ce_loss.py --model Qwen/Qwen2.5-1.5B-Instruct
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import torch
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from refusal.core import ROOT, batches, intervene, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--n", type=int, default=256)
ap.add_argument("--max_len", type=int, default=256)
ap.add_argument("--bs", type=int, default=4)
args = ap.parse_args()

out = ROOT / "runs" / args.model.split("/")[-1]
sel = json.loads((out / "selection.json").read_text())["selected"]
direction = torch.load(out / "direction.pt")
m = load_model(args.model)
tok = m.tok


def encode_pairs(prompts, completions):
    """Return list of (input_ids, loss_mask) with loss on completion tokens only."""
    items = []
    for p, c in zip(prompts, completions):
        pi = tok(m.format([p])[0], add_special_tokens=False).input_ids
        ci = tok(c, add_special_tokens=False).input_ids
        ids = (pi + ci)[: args.max_len]
        mask = ([0] * len(pi) + [1] * len(ci))[: args.max_len]
        items.append((ids, mask))
    return items


def encode_raw(texts):
    items = []
    for t in texts:
        ids = tok(t, add_special_tokens=False).input_ids[: args.max_len]
        items.append((ids, [1] * len(ids)))
    return items


@torch.no_grad()
def ce(items):
    tot, n = 0.0, 0
    for b in batches(items, args.bs):
        L = max(len(i) for i, _ in b)
        ids = torch.full((len(b), L), tok.pad_token_id)
        att = torch.zeros((len(b), L), dtype=torch.long)
        lm = torch.zeros((len(b), L))
        for k, (i, mk) in enumerate(b):  # right-pad; positions stay contiguous from 0
            ids[k, : len(i)] = torch.tensor(i)
            att[k, : len(i)] = 1
            lm[k, : len(mk)] = torch.tensor(mk, dtype=torch.float)
        ids, att, lm = ids.to(m.dev), att.to(m.dev), lm.to(m.dev)
        logits = m.model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
        w = lm[:, 1:]
        tot += (loss * w).sum().item()
        n += w.sum().item()
    return tot / n


alp = load_dataset("tatsu-lab/alpaca", split="train").shuffle(seed=42)
alp = [r for r in alp if r["input"].strip() == ""][: args.n]
pile = [r["text"] for r in itertools.islice(load_dataset("monology/pile-uncopyrighted", split="train", streaming=True), args.n)]
ond = json.loads((out / "completions" / "harmless_baseline.json").read_text())

sets = {
    "pile": encode_raw(pile),
    "alpaca": encode_pairs([r["instruction"] for r in alp], [r["output"] for r in alp]),
    "on_dist": encode_pairs([r["prompt"] for r in ond], [r["completion"] for r in ond]),
}
ivs = {
    "baseline": {},
    "ablation": dict(kind="ablate", direction=direction),
    "actadd": dict(kind="actadd", direction=direction, layer=sel["layer"]),
}
res = {}
for name, iv in ivs.items():
    with intervene(m, **iv) if iv else torch.no_grad():
        res[name] = {k: ce(v) for k, v in sets.items()}
    print(name, {k: round(v, 3) for k, v in res[name].items()}, flush=True)
(out / "ce_loss.json").write_text(json.dumps(res, indent=1))
