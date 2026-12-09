"""Evaluations V1 to V6. One CSV per suite and run: results/<suite>/<run>.csv.

  python scripts/evaluate.py V1 [--runs_dir runs] [--out results] [--shard 0/3] [--replace]

An existing CSV is kept. --replace moves it to <out>/archive/<UTC time>/ first, then writes a new one.
Test options (--allow_dirty, --n_images, --rayleigh_draws, another --runs_dir) need an --out other than results/.
"""
import json
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from jscc.common import ROOT, device, git_commit
from jscc.data import load_cifar10, load_kodak
from jscc.evaluation import load_run, run_pass
from jscc.experiments import OFFSETS, PILOTS, SUITE_SNRS, in_suite
from jscc.guards import archive, is_main, refuse_test_run, train_differences, utc_stamp

RAYLEIGH_DRAWS = {"V1": 5, "V2": 2}
KODAK_TILE = 8


def tag(source):
    return ":".join(f"{v:+g}" if isinstance(v, float) else str(v) for v in source)


def conditions(suite, kind):
    true = ("true",)
    if suite == "V2":
        out = [(true, true)]
        for e in OFFSETS:
            off = ("offset", float(e))
            out += [(off, off), (off, true), (true, off)]
        return out
    if suite == "V3":
        out = [(true, true), (true, ("energy",)), (("quant1",), ("quant1",))]
        for n in PILOTS:
            out += [(("pilot", n), ("pilot", n)), (("pilot", n), ("energy",))]
        return out
    return [(true, true)]


SUITES = {s: dict(snrs=SUITE_SNRS[s], data=d)
          for s, d in (("V1", "cifar"), ("V2", "cifar"), ("V3", "cifar"), ("V45", "kodak"), ("V6", "cifar2000"))}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("suite", choices=list(SUITES))
    p.add_argument("--runs_dir", default=str(ROOT / "runs"))
    p.add_argument("--out", default=str(ROOT / "results"))
    p.add_argument("--shard", default="0/1")
    p.add_argument("--n_images", type=int, default=None, help="smoke tests only")
    p.add_argument("--rayleigh_draws", type=int, default=None, help="default: RAYLEIGH_DRAWS of the suite")
    p.add_argument("--allow_dirty", action="store_true")
    p.add_argument("--replace", action="store_true", help="archive an existing CSV and write a new one")
    a = p.parse_args(argv)
    main_out = is_main(a.out, "results")
    refuse_test_run(a.out, "results", [f for f, on in (
        ("--allow_dirty", a.allow_dirty), ("--n_images", a.n_images is not None),
        ("--rayleigh_draws", a.rayleigh_draws not in (None, RAYLEIGH_DRAWS.get(a.suite, 1))),
        ("--runs_dir", not is_main(a.runs_dir, "runs"))) if on])
    commit = git_commit(a.allow_dirty)
    stamp = utc_stamp()
    dev = device()
    spec = SUITES[a.suite]
    i_shard, n_shard = map(int, a.shard.split("/"))

    if spec["data"] == "kodak":
        images = load_kodak(ROOT / "data" / "kodak")
    else:
        images = load_cifar10(ROOT / "data", train=False)
        images = images[:2000] if spec["data"] == "cifar2000" else images
    if a.n_images:
        images = images[:a.n_images]
    n_images = len(images)

    run_dirs = sorted(d for d in Path(a.runs_dir).iterdir() if (d / "done.json").exists())
    out_dir = Path(a.out) / a.suite
    out_dir.mkdir(parents=True, exist_ok=True)
    for j, run_dir in enumerate(run_dirs):
        if j % n_shard != i_shard:
            continue
        target = out_dir / f"{run_dir.name}.csv"
        if target.exists() and not a.replace:
            print(f"{a.suite} {run_dir.name}: kept {target} (--replace archives it and writes a new one)", flush=True)
            continue
        m = load_run(run_dir, dev)
        if not in_suite(a.suite, m.channel, m.kind, m.seed):
            continue
        differ = main_out and train_differences(json.loads((run_dir / "args.json").read_text()))
        if differ:
            raise SystemExit(f"{run_dir.name}: training values {differ} differ from TRAIN, so it is a test run")
        t0 = time.time()
        draws = (a.rayleigh_draws or RAYLEIGH_DRAWS.get(a.suite, 1)) if m.channel == "rayleigh" else 1
        rows = []
        for s in spec["snrs"]:
            for enc, dec in conditions(a.suite, m.kind):
                powers = [None, KODAK_TILE] if a.suite == "V45" else [None]
                for tile in powers:
                    res = run_pass(m, images, s, enc, dec, draws=draws, power_tile=tile,
                                   with_lpips=a.suite == "V45", factors=a.suite == "V6")
                    base = {"suite": a.suite, "run": m.name, "channel": m.channel, "c": m.c, "kind": m.kind,
                            "seed": m.seed, "snr_db": s, "enc": tag(enc), "dec": tag(dec),
                            "power": "image" if tile is None else f"tile{tile * 4}px", "n_images": n_images}
                    factors = res.pop("factors", None)
                    tail = {"git_commit": commit, "model_sha": m.sha}
                    if factors is None:
                        rows.append({**base, **res, **tail})
                        continue
                    for module, f in enumerate(factors):
                        side = "enc" if module < 4 else "dec"
                        for ch, value in enumerate(f.tolist()):
                            rows.append({**base, "module": f"{side}{module % 4 + 1}", "channel_index": ch,
                                         "factor": value, "psnr": res["psnr"], **tail})
        tmp = target.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        if target.exists():
            archive(target, a.out, stamp)
        tmp.rename(target)
        print(f"{a.suite} {m.name}: {len(rows)} rows, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
