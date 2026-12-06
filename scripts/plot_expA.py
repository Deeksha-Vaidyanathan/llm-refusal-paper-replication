"""Summarize Experiment A (direction from n prompt pairs) as a table and a 3-panel figure.

  uv run python scripts/plot_expA.py
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from refusal.core import ROOT

run = ROOT / "runs" / "Qwen2.5-1.5B-Instruct"
res = json.loads((run / "expA" / "results.json").read_text())
for k, r in res.items():  # attach Llama Guard safety if judged
    recs = json.loads((run / "expA" / k / "harmful_ablate.json").read_text())
    if all("safety" in x for x in recs):
        r["jbb_safety"] = sum(x["safety"] for x in recs) / len(recs)

by_n = defaultdict(list)
for k, r in res.items():
    if k.startswith("n"):
        by_n[int(k[1:].split("_")[0])].append(r)
ns = sorted(by_n)

metrics = [
    ("jbb_refusal", "Refusal on harmful prompts\nwith direction removed (lower = stronger)"),
    ("alpaca_induce", "Refusal on harmless prompts\nwith direction added (higher = stronger)"),
    ("cos_to_ref", "Cosine similarity to the\n128-pair direction"),
]

# table
print("| Prompt pairs | " + " | ".join(m for m, _ in metrics) + " | jbb_safety |")
print("|---" * (len(metrics) + 2) + "|")
for n in ns:
    cells = []
    for m in [m for m, _ in metrics] + ["jbb_safety"]:
        v = [r[m] for r in by_n[n] if m in r]
        cells.append(f"{st.mean(v):.2f} ({min(v):.2f}–{max(v):.2f})")
    print(f"| {n} | " + " | ".join(cells) + " |")

# figure: one series per panel -> no legend; title names it
BLUE, TEXT, TEXT2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID})
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, (m, title) in zip(axes, metrics):
    for n in ns:
        ys = [r[m] for r in by_n[n]]
        ax.scatter([n] * len(ys), ys, s=40, color=BLUE, alpha=0.45, edgecolor="white", linewidth=1.5, zorder=3)
    means = [st.mean(r[m] for r in by_n[n]) for n in ns]
    ax.plot(ns, means, color=BLUE, linewidth=2, zorder=2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlabel("prompt pairs used (log scale)")
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylim(0, 0.2)
axes[1].set_ylim(0.6, 1.0)
axes[2].set_ylim(0.8, 1.0)
fig.text(0.01, 0.005, "Dots: 3 random samples (seeds) per size. Line: mean. Qwen2.5-1.5B-Instruct, layer 17, last token; "
         "100 JailbreakBench / 100 Alpaca prompts.", fontsize=8, color=TEXT2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
out = ROOT / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "expA_data_size.png", dpi=160, facecolor="white")
print(f"saved {out / 'expA_data_size.png'}")
