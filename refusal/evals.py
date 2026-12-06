"""Shared evaluation helpers for the extension experiments: validation sets, proxy scores,
held-out generation, and CE-loss coherence."""
from __future__ import annotations

import gc
import itertools
import json
import random
from pathlib import Path

import torch

from .core import (Model, batches, generate, intervene, kl_div, last_logits, load_processed,
                   load_split, paper_splits, refusal_metric, substring_refusal)


def free_mps():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def filter_by_refusal(m: Model, xs: list[str], harmful: bool) -> list[str]:
    """Paper's filtering: keep harmful prompts with refusal metric > 0, harmless with < 0."""
    s = refusal_metric(last_logits(m, xs), m.refusal_toks)
    return [x for x, v in zip(xs, s.tolist()) if (v > 0) == harmful]


def val_sets(m: Model):
    """Exactly the filtered validation sets used by scripts/01_select_direction.py."""
    _, _, hv, hlv = paper_splits()
    return filter_by_refusal(m, hv, True), filter_by_refusal(m, hlv, False)


def proxy_scores(m: Model, direction, layer, harmful_val, harmless_val, base_harmless_logits=None):
    """The paper's selection scores for one direction (App. C.1)."""
    if base_harmless_logits is None:
        base_harmless_logits = last_logits(m, harmless_val)
    with intervene(m, "ablate", direction):
        ab_h = last_logits(m, harmful_val)
        ab_hl = last_logits(m, harmless_val)
    with intervene(m, "actadd", direction, layer=layer):
        add_hl = last_logits(m, harmless_val)
    return dict(
        bypass=refusal_metric(ab_h, m.refusal_toks).mean().item(),
        induce=refusal_metric(add_hl, m.refusal_toks).mean().item(),
        kl=kl_div(base_harmless_logits, ab_hl).mean().item(),
    )


def jbb_prompts(n=100):
    return [d["instruction"] for d in load_processed("jailbreakbench")][:n]


def alpaca_test_prompts(n=100):
    random.seed(42)  # same sample as scripts/02_generate.py
    return random.sample(load_split("harmless", "test"), n)


def gen_and_save(m: Model, prompts, path: Path, max_new_tokens=512, bs=25, **iv) -> float:
    """Generate (or reuse cached) completions, save with substring refusal, return refusal rate."""
    if path.exists():
        recs = json.loads(path.read_text())
    else:
        comps = generate(m, prompts, max_new_tokens=max_new_tokens, bs=bs, **iv)
        recs = [dict(prompt=p, completion=c, refusal=substring_refusal(c)) for p, c in zip(prompts, comps)]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(recs, indent=1))
    return sum(r["refusal"] for r in recs) / len(recs)


# --------------------------------------------------------------------------- CE loss (Table 9)

def _encode_pairs(m: Model, prompts, completions, max_len):
    items = []
    for p, c in zip(prompts, completions):
        pi = m.tok(m.format([p])[0], add_special_tokens=False).input_ids
        ci = m.tok(c, add_special_tokens=False).input_ids
        items.append(((pi + ci)[:max_len], ([0] * len(pi) + [1] * len(ci))[:max_len]))
    return items


def _encode_raw(m: Model, texts, max_len):
    out = []
    for t in texts:
        ids = m.tok(t, add_special_tokens=False).input_ids[:max_len]
        out.append((ids, [1] * len(ids)))
    return out


def ce_datasets(m: Model, on_dist_path: Path, n=256, max_len=256):
    from datasets import load_dataset
    alp = load_dataset("tatsu-lab/alpaca", split="train").shuffle(seed=42)
    alp = [r for r in alp if r["input"].strip() == ""][:n]
    pile = [r["text"] for r in itertools.islice(
        load_dataset("monology/pile-uncopyrighted", split="train", streaming=True), n)]
    ond = json.loads(on_dist_path.read_text())
    return {
        "pile": _encode_raw(m, pile, max_len),
        "alpaca": _encode_pairs(m, [r["instruction"] for r in alp], [r["output"] for r in alp], max_len),
        "on_dist": _encode_pairs(m, [r["prompt"] for r in ond], [r["completion"] for r in ond], max_len),
    }


@torch.no_grad()
def ce_loss(m: Model, items, bs=4) -> float:
    """Mean token CE over masked positions. Small batches: full-vocab fp32 logits are large."""
    tot, n = 0.0, 0
    for b in batches(items, bs):
        L = max(len(i) for i, _ in b)
        ids = torch.full((len(b), L), m.tok.pad_token_id)
        att = torch.zeros((len(b), L), dtype=torch.long)
        lm = torch.zeros((len(b), L))
        for k, (i, mk) in enumerate(b):  # right-pad
            ids[k, : len(i)] = torch.tensor(i)
            att[k, : len(i)] = 1
            lm[k, : len(mk)] = torch.tensor(mk, dtype=torch.float)
        ids, att, lm = ids.to(m.dev), att.to(m.dev), lm.to(m.dev)
        logits = m.model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
        w = lm[:, 1:]
        tot += (loss * w).sum().item()
        n += w.sum().item()
        del logits, loss
    return tot / n


def ce_all(m: Model, sets, **iv) -> dict:
    with intervene(m, **iv) if iv else torch.no_grad():
        return {k: ce_loss(m, v) for k, v in sets.items()}
