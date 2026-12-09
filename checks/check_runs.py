"""Check the trained runs against jscc/experiments.py. Exit code 1 on any failure.

  python checks/check_runs.py [--runs_dir runs] [--only REGEX] [--epochs 100] [--lr_drop 75]
"""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jscc.common import ROOT, file_sha
from jscc.experiments import TRAIN, all_runs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from claims import spike_epochs  # noqa: E402  the one definition of a loss spike


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs_dir", default=str(ROOT / "runs"))
    p.add_argument("--only", default=None)
    p.add_argument("--epochs", type=int, default=TRAIN["epochs"])
    p.add_argument("--lr_drop", type=int, default=TRAIN["lr_drop"])
    a = p.parse_args()
    expected = [r for r in all_runs() if a.only is None or re.search(a.only, r["name"])]
    fails, warns, commits = [], [], set()
    for r in expected:
        d = Path(a.runs_dir) / r["name"]
        if not (d / "done.json").exists():
            fails.append(f"{r['name']}: no done.json")
            continue
        args = json.loads((d / "args.json").read_text())
        done = json.loads((d / "done.json").read_text())
        for key in ("channel", "c", "kind", "seed"):
            if args[key] != r[key]:
                fails.append(f"{r['name']}: args {key} = {args[key]}, expected {r[key]}")
        if (args["snr"] is None) != (r["snr"] is None) or (r["snr"] is not None and args["snr"] != r["snr"]):
            fails.append(f"{r['name']}: args snr = {args['snr']}, expected {r['snr']}")
        for key in ("lr", "bs", "pilots", "clip"):
            if args[key] != TRAIN[key]:
                fails.append(f"{r['name']}: args {key} = {args[key]}, expected {TRAIN[key]}")
        if args["epochs"] != a.epochs or args["lr_drop"] != a.lr_drop:
            fails.append(f"{r['name']}: epochs {args['epochs']}, lr_drop {args['lr_drop']}")
        commits.add(args["git_commit"])
        if args["git_commit"].endswith("-dirty"):
            fails.append(f"{r['name']}: trained from a dirty tree")
        if file_sha(d / "model.pt") != done["model_sha"]:
            fails.append(f"{r['name']}: model.pt hash differs from done.json")
        rows = list(csv.DictReader(open(d / "log.csv")))
        if len(rows) != a.epochs:
            fails.append(f"{r['name']}: {len(rows)} epochs in log.csv")
            continue
        mse = [float(x["train_mse"]) for x in rows]
        lrs = [float(x["lr"]) for x in rows]
        if not all(math.isfinite(v) for v in mse):
            fails.append(f"{r['name']}: non-finite loss")
        want_lr = [args["lr"] if e < a.lr_drop else args["lr"] / 10 for e in range(1, a.epochs + 1)]
        if any(abs(x - y) > 1e-12 for x, y in zip(lrs, want_lr)):
            fails.append(f"{r['name']}: learning-rate schedule differs")
        if mse[-1] >= mse[0]:
            fails.append(f"{r['name']}: loss did not fall ({mse[0]:.5f} -> {mse[-1]:.5f})")
        if mse[-1] > 1.02 * min(mse):
            warns.append(f"{r['name']}: final loss {mse[-1]:.5f} is above the best loss {min(mse):.5f}")
        spikes = spike_epochs(mse)
        if spikes:
            warns.append(f"{r['name']}: loss more than doubled in epochs {spikes}")
    if len(commits) > 1:
        fails.append(f"runs come from {len(commits)} commits: {sorted(commits)}")
    print(f"{len(expected)} runs expected, commits {sorted(commits)}")
    for w in warns:
        print("WARN", w)
    for f in fails:
        print("FAIL", f)
    print("PASS" if not fails else f"{len(fails)} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
