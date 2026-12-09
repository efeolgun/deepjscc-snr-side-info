"""Every figure in figures/ is the one scripts/figures.py drew from the current main result CSV files.

  python checks/check_figures.py [--root .]

Reads figures/MANIFEST.tsv (written by scripts/figures.py). Fails when a figure file (.pdf .png .svg .eps .jpg)
has no manifest row, when its sha256 differs from the row, when a manifest row names a figure that does not
exist, when a row was drawn from results other than the main results/ folder, when the sha256 of an input CSV
differs from the file in results/ now (or the file is gone), or when the commit of a row is not in the history
of HEAD. The check column must be final or draft, and a file that carries the draft marker (scripts/figures.py
writes it into every draft figure) may not have a final row, whatever the manifest says. With --final (scripts/build_report.py for submission) a draft
figure fails too. The pre-commit hook runs it on the staged snapshot. Exit code 1 on any failure.
"""
import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ("figure", "sha256", "inputs", "git_commit", "results", "check")
DRAFT_MARKER = b"jscc-draft-figure"  # scripts/figures.py writes it into every draft figure file
FIGURE_SUFFIXES = (".pdf", ".png", ".svg", ".eps", ".jpg", ".jpeg")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(root, final=False):
    root, fails = Path(root), []
    folder = root / "figures"
    if not folder.exists():
        return fails
    figures = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in FIGURE_SUFFIXES)
    manifest_path = folder / "MANIFEST.tsv"
    if not manifest_path.exists():
        if figures:
            fails.append("figures/MANIFEST.tsv is missing: draw the figures with scripts/figures.py")
        return fails
    lines = manifest_path.read_text().splitlines()
    if not lines or tuple(lines[0].split("\t")) != COLUMNS:
        return [f"figures/MANIFEST.tsv: the header must be {' '.join(COLUMNS)}"]
    rows = {}
    for i, line in enumerate(lines[1:], 2):
        parts = line.split("\t")
        if len(parts) != len(COLUMNS):
            fails.append(f"figures/MANIFEST.tsv:{i}: {len(parts)} fields")
            continue
        rows[parts[0]] = dict(zip(COLUMNS, parts))
    for f in figures:
        rel = f.relative_to(folder).as_posix()
        row = rows.get(rel)
        if row is None:
            fails.append(f"figures/{rel}: no row in figures/MANIFEST.tsv (not drawn by scripts/figures.py)")
        elif sha256(f) != row["sha256"]:
            fails.append(f"figures/{rel}: sha256 differs from figures/MANIFEST.tsv (edited, or drawn elsewhere)")
        if DRAFT_MARKER in f.read_bytes() and (final or row is None or row["check"] != "draft"):
            fails.append(f"figures/{rel}: the file was drawn as a draft (it carries {DRAFT_MARKER.decode()}) but its "
                         f"row says {row['check'] if row else 'nothing'}: redraw after check_results --final passes")
    commits = set()
    for name, row in rows.items():
        if not (folder / name).exists():
            fails.append(f"figures/MANIFEST.tsv: {name} does not exist")
        if row["results"] != "results":
            fails.append(f"figures/{name}: drawn from {row['results']}, not the main results/")
        if row["check"] not in ("final", "draft"):
            fails.append(f"figures/{name}: check {row['check']!r} is not final or draft")
        elif final and row["check"] == "draft":
            fails.append(f"figures/{name}: a draft figure (marked DRAFT): redraw after check_results --final passes")
        for item in filter(None, row["inputs"].split(";")):
            path, _, digest = item.rpartition("=")
            csv = root / path
            if not path.startswith("results/") or ".." in Path(path).parts:
                fails.append(f"figures/{name}: input {path} is not in results/")
            elif not csv.exists():
                fails.append(f"figures/{name}: input {path} does not exist: redraw")
            elif sha256(csv) != digest:
                fails.append(f"figures/{name}: input {path} changed since the figure was drawn: redraw")
        if not row["inputs"]:
            fails.append(f"figures/{name}: no input CSV files")
        commits.add(row["git_commit"])
    for c in sorted(commits):
        ok = subprocess.run(["git", "merge-base", "--is-ancestor", c, "HEAD"], cwd=root,
                            capture_output=True).returncode == 0
        if not ok:
            fails.append(f"figures/MANIFEST.tsv: commit {c!r} is not in the history of HEAD")
    return fails


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--final", action="store_true", help="draft figures fail too (a build for submission)")
    a = p.parse_args(argv)
    fails = check(a.root, a.final)
    for f in fails:
        print("FAIL", f)
    print("PASS" if not fails else f"{len(fails)} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
