"""Train every run of jscc/experiments.py that is not finished, with a few workers in parallel.

Every run records the git commit of the code, and the tracked files must stay unchanged while the queue runs.
To keep editing during a long queue, run it from a separate git worktree pinned to one commit:

  python scripts/run_queue.py --runs_dir <main>/runs --logs_dir <main>/logs

Runs whose done.json exists with the expected epoch count are skipped. Arguments after -- go to train.py.

Logs: <logs_dir>/train/<run>.log for each run (appended), <logs_dir>/queue.log for starts and ends.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jscc.common import ROOT, git_commit
from jscc.experiments import TRAIN, all_runs

LOGS = ROOT / "logs"
QUICK_FAIL_S = 60


def log(msg):
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with open(LOGS / "queue.log", "a") as f:
        f.write(line + "\n")


def finished(run_dir, epochs):
    f = run_dir / "done.json"
    return f.exists() and json.loads(f.read_text())["epochs"] == epochs


def alive(run_dir):
    f = run_dir / "running.pid"
    if not f.exists():
        return False
    try:
        os.kill(int(f.read_text()), 0)
        return True
    except PermissionError:
        return True
    except (ProcessLookupError, ValueError):
        return False


def command(r, runs_dir, extra):
    cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), "--channel", r["channel"], "--c", str(r["c"]),
           "--kind", r["kind"], "--seed", str(r["seed"]), "--out", str(runs_dir), *extra]
    return cmd + (["--snr", str(r["snr"])] if r["snr"] is not None else [])


def main():
    global LOGS
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--runs_dir", default=str(ROOT / "runs"))
    p.add_argument("--logs_dir", default=str(LOGS))
    p.add_argument("--only", default=None, help="regular expression on run names")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="arguments passed on to train.py after --")
    a = p.parse_args()
    LOGS = Path(a.logs_dir)
    extra = [x for x in a.extra if x != "--"]
    epochs = int(extra[extra.index("--epochs") + 1]) if "--epochs" in extra else TRAIN["epochs"]
    commit = git_commit(allow_dirty="--allow_dirty" in extra)
    runs_dir = Path(a.runs_dir)
    (LOGS / "train").mkdir(parents=True, exist_ok=True)
    todo = [r for r in all_runs() if (a.only is None or re.search(a.only, r["name"]))
            and not finished(runs_dir / r["name"], epochs)]
    busy = [r["name"] for r in todo if alive(runs_dir / r["name"])]
    todo = [r for r in todo if r["name"] not in busy]
    log(f"queue start: {len(todo)} runs, {a.workers} workers, commit {commit}, code {ROOT}, runs_dir {runs_dir}"
        + (f", still running elsewhere: {busy}" if busy else ""))
    active, failed, quick_fails = {}, [], 0
    while todo or active:
        while todo and len(active) < a.workers:
            r = todo.pop(0)
            out = open(LOGS / "train" / f"{r['name']}.log", "a")
            out.write(f"--- {datetime.now().isoformat(timespec='seconds')} commit {commit}\n")
            out.flush()
            active[r["name"]] = (subprocess.Popen(command(r, runs_dir, extra), stdout=out, stderr=subprocess.STDOUT,
                                                  cwd=ROOT), out, time.time())
            log(f"start {r['name']}")
        time.sleep(5)
        for name, (proc, out, t0) in list(active.items()):
            if proc.poll() is None:
                continue
            out.close()
            del active[name]
            minutes = (time.time() - t0) / 60
            if proc.returncode == 0:
                quick_fails = 0
                log(f"done {name} after {minutes:.1f} min")
                continue
            failed.append(name)
            quick_fails = quick_fails + 1 if minutes * 60 < QUICK_FAIL_S else 0
            log(f"FAILED (exit {proc.returncode}) {name} after {minutes:.1f} min")
            if quick_fails >= 2:
                log("two runs in a row failed at once: no new runs start")
                todo = []
    log(f"queue end: {len(failed)} failed {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
