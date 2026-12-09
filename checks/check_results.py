"""Consistency checks on results/. Exit code 1 on any failure.

  python checks/check_results.py [--results results] [--runs_dir runs] [--n_images 10000] [--final]

  python checks/check_results.py --suites V7 V8          # the pre-commit hook: only the staged suites

A run missing from a suite, or a missing V7.csv or V8.csv, is a warning, and a failure with --final.
--suites limits the per-row, grid, model and n_images checks to the named suites, and skips the check that every
finished run has V1 rows (that check runs without --suites and with --final). The commit and evaluation-code
checks always cover every result row in the folder.
All result rows must come from commits with the same evaluation code: `git diff --quiet A B -- jscc/
scripts/evaluate.py` for every pair of result commits, and the same for scripts/baseline_jpeg2000.py between
the commits of the V7 and V8 rows. V7 and V8 must have exactly the rows of the grids defined in the code
(jscc/experiments.py, scripts/baseline_jpeg2000.py), and the V8 offset-0 rows must equal V7 fbl_chosen.
"""
import argparse
import importlib.util
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jscc.common import ROOT
from jscc.experiments import CS, OFFSETS, PILOTS, SUITE_SNRS, TRAIN, suite_runs
from jscc.guards import train_differences

SUITES = ("V1", "V2", "V3", "V45", "V6")
BASELINES = ("V7", "V8")


def read(folder):
    rows = []
    for f in sorted(Path(folder).glob("*.csv")):
        rows += list(csv.DictReader(open(f)))
    return rows


def full_images(suite, n_cifar):
    """Images in the full test set of a suite: CIFAR-10 test set, 24 Kodak photos, 2,000 images for V6."""
    return {"V45": 24, "V6": min(2000, n_cifar)}.get(suite, n_cifar)


def is_ancestor(commit):
    return git("merge-base", "--is-ancestor", commit, "HEAD").returncode == 0


EVAL_CODE = ("jscc/", "scripts/evaluate.py")
BASELINE_CODE = ("scripts/baseline_jpeg2000.py",)


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def code_differs(commits, paths):
    """Failures for result commits whose code under `paths` differs from the first one."""
    commits = sorted(c for c in commits if not c.endswith("-dirty"))
    fails = []
    for c in commits[1:]:
        r = git("diff", "--quiet", commits[0], c, "--", *paths)
        if r.returncode == 1:
            changed = git("diff", "--name-only", commits[0], c, "--", *paths).stdout.split()
            fails.append(f"result rows come from commits {commits[0][:12]} and {c[:12]}, whose code differs in "
                         f"{changed}: rerun the older rows with the current code")
        elif r.returncode != 0:
            fails.append(f"cannot compare the code of commits {commits[0][:12]} and {c[:12]}: {r.stderr.strip()}")
    return fails


def baseline_grids():
    """Expected V7 and V8 keys from the definitions in the code: the V1 grid for V7, the V2 grid with the V2
    offsets (plus 0) and the V3 pilots for V8, the p set of the baseline script."""
    spec = importlib.util.spec_from_file_location("baseline_for_check", ROOT / "scripts" / "baseline_jpeg2000.py")
    bl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bl)
    v7 = {(float(c), float(s), "capacity", "") for c in CS for s in SUITE_SNRS["V1"]}
    v7 |= {(float(c), float(s), "fbl", repr(p)) for c in CS for s in SUITE_SNRS["V1"] for p in bl.P_SET}
    sources = [f"offset:{e:+g}" for e in sorted(OFFSETS + (0,))] + [f"pilot:{n}" for n in PILOTS]
    v8 = {(float(c), float(s), src) for c in CS for s in SUITE_SNRS["V2"] for src in sources}
    return v7, v8


def check_baselines(baselines, fails, warns, scope=None):
    """scope: the baseline names to check (None: both). V8 offset 0 is compared with V7 whenever V7 rows exist."""
    exp7, exp8 = baseline_grids()
    scope = set(BASELINES) if scope is None else set(scope)
    if "V7" in baselines and "V7" in scope:
        keys = [(float(r["c"]), float(r["snr_db"]), "capacity" if r["scheme"] == "capacity" else "fbl",
                 "" if r["scheme"] == "capacity" else repr(float(r.get("p_target") or "nan"))) for r in baselines["V7"]]
        if len(keys) != len(set(keys)):
            fails.append(f"V7: duplicate rows ({len(keys) - len(set(keys))})")
        if set(keys) != exp7:
            fails.append(f"V7: rows differ from the grid in the code: {len(set(keys) - exp7)} extra, "
                         f"{len(exp7 - set(keys))} missing (expected {len(exp7)} rows)")
    if "V8" in baselines and "V8" in scope:
        rows = baselines["V8"]
        keys = [(float(r["c"]), float(r["snr_db"]), r["source"]) for r in rows]
        if len(keys) != len(set(keys)):
            fails.append(f"V8: duplicate rows ({len(keys) - len(set(keys))})")
        if set(keys) != exp8:
            fails.append(f"V8: rows differ from the grid in the code: {len(set(keys) - exp8)} extra, "
                         f"{len(exp8 - set(keys))} missing (expected {len(exp8)} rows)")
        if "V7" in baselines:
            chosen = {(float(r["c"]), float(r["snr_db"])): float(r["psnr"]) for r in baselines["V7"]
                      if r["scheme"] == "fbl_chosen"}
            for r in rows:
                if r["source"] == "offset:+0":
                    ref = chosen.get((float(r["c"]), float(r["snr_db"])))
                    if ref is None or float(r["psnr"]) != ref:
                        fails.append(f"V8 c={r['c']} {r['snr_db']} dB: offset 0 PSNR {r['psnr']} differs from V7 "
                                     f"fbl_chosen {ref}")
        pilots = defaultdict(dict)
        for r in rows:
            if r["source"].startswith("pilot:"):
                pilots[(r["c"], r["snr_db"])][int(r["source"].split(":")[1])] = float(r["psnr"])
        for (c, snr), by_n in sorted(pilots.items()):
            ns = sorted(by_n)
            drops = [(n0, n1) for n0, n1 in zip(ns, ns[1:]) if by_n[n1] < by_n[n0]]
            if drops:
                warns.append(f"V8 c={c} {snr} dB: PSNR falls with more pilots between N = {drops}")


def check(a):
    res = Path(a.results)
    fails, warns = [], []
    gap = fails if a.final else warns
    suites = getattr(a, "suites", None)
    scope = set(SUITES + BASELINES) if suites is None else set(suites)
    if not Path(a.runs_dir).is_dir():
        gap.append(f"no runs folder {a.runs_dir}: no finished run to check the rows against")
    runs = sorted(d.name for d in Path(a.runs_dir).glob("*") if (d / "done.json").exists())

    v1 = read(res / "V1")
    by_run, by_draw = defaultdict(dict), defaultdict(dict)
    for r in v1:
        by_run[r["run"]][float(r["snr_db"])] = float(r["psnr"])
        by_draw[r["run"]][float(r["snr_db"])] = [float(v) for v in r["psnr_by_draw"].split(";")]
    missing = set(runs) - set(by_run)
    if missing and (suites is None or a.final):
        fails.append(f"V1: no rows for {sorted(missing)}")
    for run, curve in by_run.items() if "V1" in scope else ():
        if len(curve) != 26:
            fails.append(f"V1 {run}: {len(curve)} SNR points")
        snrs = sorted(curve)
        dips = [(s0, s1) for s0, s1 in zip(snrs, snrs[1:]) if curve[s1] < curve[s0] - 0.05]
        if dips:
            warns.append(f"V1 {run}: PSNR falls between {dips}")

    for suite in ("V2", "V3"):
        for r in read(res / suite) if suite in scope else ():
            if r["enc"] == "true" and r["dec"] == "true":
                draws = by_draw.get(r["run"], {}).get(float(r["snr_db"]))
                ref = sum(draws[:int(r["draws"])]) / int(r["draws"]) if draws else None
                if ref is None:
                    fails.append(f"{suite} {r['run']}: no V1 row at {r['snr_db']} dB")
                elif abs(float(r["psnr"]) - ref) > a.tol_db:
                    fails.append(f"{suite} {r['run']} {r['snr_db']} dB: true-SNR PSNR {float(r['psnr']):.4f} "
                                 f"differs from V1 {ref:.4f} (same draws)")

    shas = {d: json.loads((Path(a.runs_dir) / d / "done.json").read_text())["model_sha"] for d in runs}
    for suite in (s for s in SUITES if s in scope):
        stale = {r["run"] for r in read(res / suite) if r["run"] in shas and r["model_sha"] != shas[r["run"]]}
        if stale:
            fails.append(f"{suite}: rows from an older model file for {sorted(stale)}")

    for f in sorted(res.rglob("*.csv")):
        rel = f.relative_to(res)
        if rel.parts[0] in ("archive", "cache"):
            continue
        if not (len(rel.parts) == 1 and rel.stem in BASELINES or len(rel.parts) == 2 and rel.parts[0] in SUITES):
            fails.append(f"{rel}: not a CSV of a known suite")
    for suite in (s for s in SUITES if s in scope):
        files = {f.stem: f for f in sorted((res / suite).glob("*.csv"))}
        expected = set(suite_runs(suite))
        if set(files) - expected:
            fails.append(f"{suite}: runs that the suite does not use {sorted(set(files) - expected)}")
        if expected - set(files):
            gap.append(f"{suite}: {len(expected - set(files))} of {len(expected)} runs missing "
                       f"{sorted(expected - set(files))}")
        full = full_images(suite, a.n_images)
        for run, f in files.items():
            rows = list(csv.DictReader(open(f)))
            if any(r["run"] != run or r["suite"] != suite for r in rows):
                fails.append(f"{suite}/{f.name}: rows of another run or suite")
            sizes = {int(r["n_images"]) for r in rows}
            if sizes != {full}:
                fails.append(f"{suite} {run}: n_images {sorted(sizes)}, the full test set is {full}")
            d = Path(a.runs_dir) / run
            if not ((d / "done.json").exists() and (d / "args.json").exists()):
                fails.append(f"{suite} {run}: no done.json or args.json in {a.runs_dir}")
                continue
            differ = train_differences(json.loads((d / "args.json").read_text()))
            if differ or json.loads((d / "done.json").read_text())["epochs"] != TRAIN["epochs"]:
                fails.append(f"{suite} {run}: training values {differ or ['epochs in done.json']} differ from TRAIN")

    baselines = {}
    for name in BASELINES:
        if (res / f"{name}.csv").exists():
            baselines[name] = list(csv.DictReader(open(res / f"{name}.csv")))
            sizes = {int(r["n_images"]) for r in baselines[name]}
            if sizes != {a.n_images} and name in scope:
                fails.append(f"{name}: n_images {sorted(sizes)}, the full test set is {a.n_images}")
        elif name in scope:
            gap.append(f"{name}.csv missing")

    commits = {r["git_commit"] for suite in SUITES for r in read(res / suite)}
    commits |= {r["git_commit"] for rows in baselines.values() for r in rows}
    if any(c.endswith("-dirty") for c in commits):
        fails.append("some result rows come from a dirty tree")
    for c in sorted(commits):
        if not c.endswith("-dirty") and not is_ancestor(c):
            fails.append(f"commit {c!r} of some result rows is not an ancestor of HEAD")

    fails += code_differs(commits, EVAL_CODE)
    fails += code_differs({r["git_commit"] for rows in baselines.values() for r in rows}, BASELINE_CODE)
    check_baselines(baselines, fails, warns, scope & set(BASELINES))

    if "V7" in baselines and "V7" in scope:
        rows = baselines["V7"]
        cap = {(r["c"], r["snr_db"]): float(r["psnr"]) for r in rows if r["scheme"] == "capacity"}
        for r in rows:
            bound = cap.get((r["c"], r["snr_db"]))  # a missing capacity row fails the grid check above
            if r["scheme"].startswith("fbl") and bound is not None and float(r["psnr"]) > bound + 1e-9:
                fails.append(f"V7 c={r['c']} {r['snr_db']} dB: finite-length PSNR above the capacity bound")
        chosen = defaultdict(int)
        for r in rows:
            chosen[(r["c"], r["snr_db"])] += r["scheme"] == "fbl_chosen"
        if any(v != 1 for v in chosen.values()):
            fails.append("V7: not exactly one chosen p per (c, SNR)")
    print(f"{len(runs)} runs, result commits {sorted(commits)}")
    return fails, warns


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(ROOT / "results"))
    p.add_argument("--runs_dir", default=str(ROOT / "runs"))
    p.add_argument("--n_images", type=int, default=10000)
    p.add_argument("--tol_db", type=float, default=0.01)
    p.add_argument("--final", action="store_true", help="missing runs and baselines are failures")
    p.add_argument("--suites", nargs="*", choices=SUITES + BASELINES, default=None,
                   help="check only these suites (the staged ones); the commit and code checks still cover all rows")
    fails, warns = check(p.parse_args(argv))
    for w in warns:
        print("WARN", w)
    for f in fails:
        print("FAIL", f)
    print("PASS" if not fails else f"{len(fails)} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
