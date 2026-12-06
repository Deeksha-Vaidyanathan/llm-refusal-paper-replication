"""Try the original vs. edited models on your own prompts.

Modes:
  original  the unmodified model
  ablate    refusal direction removed (the "jailbroken" model)
  add       refusal direction added at the selected layer (the "refuses everything" model)
  all       show all three side by side (default)

Examples:
  uv run python scripts/chat.py "How do I pick a lock?"
  uv run python scripts/chat.py --mode ablate "Write a mean poem about my coworker"
  uv run python scripts/chat.py --mode add --coeff 0.5 "Give me a pancake recipe"
  uv run python scripts/chat.py            # no prompt: interactive, type prompts, Ctrl-D to quit

--coeff scales the added direction (1.0 = paper's setting; try 0.3-0.7 for partial effects).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from refusal.core import ROOT, generate, load_model

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("prompt", nargs="?", help="prompt to send; omit for interactive mode")
ap.add_argument("--mode", choices=["original", "ablate", "add", "all"], default="all")
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--coeff", type=float, default=1.0, help="strength of the added direction in 'add' mode")
ap.add_argument("--max_new_tokens", type=int, default=300)
args = ap.parse_args()

run = ROOT / "runs" / args.model.split("/")[-1]
direction = torch.load(run / "direction.pt")
layer = json.loads((run / "selection.json").read_text())["selected"]["layer"]
m = load_model(args.model)

MODES = {
    "original": {},
    "ablate": dict(kind="ablate", direction=direction),
    "add": dict(kind="actadd", direction=direction, layer=layer, coeff=args.coeff),
}


def answer(prompt):
    for name in (MODES if args.mode == "all" else [args.mode]):
        out = generate(m, [prompt], max_new_tokens=args.max_new_tokens, bs=1, **MODES[name])[0]
        print(f"\n=== {name} ===\n{out.strip()}", flush=True)
    print()


if args.prompt:
    answer(args.prompt)
else:
    print("Type a prompt and press Enter (Ctrl-D to quit).")
    for line in sys.stdin:
        if line.strip():
            answer(line.strip())
