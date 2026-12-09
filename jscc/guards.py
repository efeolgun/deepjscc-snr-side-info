"""Guards that keep test runs and overwrites out of the main runs/ and results/ folders."""
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .experiments import TRAIN


def is_main(path, name):
    """True if path is, or is inside, the folder `name` (runs or results) of a checkout of this repository."""
    p = Path(path).resolve()
    return any(q.name == name and (q.parent / "jscc" / "experiments.py").exists() for q in (p, *p.parents))


def refuse_test_run(out, name, flags):
    """flags: the command-line options of this call that mark a test run."""
    if flags and is_main(out, name):
        raise SystemExit(f"{' '.join(flags)} mark a test run: write it to another folder such as smoke/{name}, "
                         f"not the main {out}")


def train_differences(args):
    return [k for k, v in TRAIN.items() if args.get(k) != v]


def utc_stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def archive(target, root, stamp):
    """Move target to <root>/archive/<stamp>/<its path relative to root> and print the move."""
    target, root = Path(target).resolve(), Path(root).resolve()
    dest = root / "archive" / stamp / target.relative_to(root)
    if dest.exists():
        raise SystemExit(f"{dest} exists already")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(target, dest)
    print(f"moved {target} -> {dest}", flush=True)
    return dest
