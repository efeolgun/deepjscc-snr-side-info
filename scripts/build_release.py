"""Build the report from the shipped results and check that every number regenerates.

  python scripts/build_release.py

This is the build for this repository. It needs no development history. Steps, each must pass:

 1. claims.py regenerates results/claims.json, report/numbers.tex, report/litnumbers.tex and generated/ from
    results/. The build fails if any of these files differs from the shipped one (the shipped one is restored).
 2. design_numbers.py --check: report/design.tex equals what the code computes.
 3. check_results.py --final and check_figures.py --final: the result tables are complete and consistent, and every
    figure was drawn from the current result tables. The only failures they may report are the ones that look up a
    commit of the development repository ("is not an ancestor of HEAD", "cannot compare the code of commits",
    "is not in the history of HEAD"). Those commits are not in this repository, so they are ignored.
 4. check_numbers.py (every number of the report comes from a generated file), check_assertions.py (every
    sentence that states a sign, range, count or extreme agrees with results/claims.json), check_citations.py and
    check_style.py.
 5. tectonic compiles report/report.tex (only cached files, no download) into build/report/report.pdf.
 6. The LaTeX and BibTeX logs hold no undefined reference, citation or macro. The PDF text holds no "??", no DRAFT,
    no TODO, and every number in it is a value of a generated file, an allowlist entry or a document position.
 7. The PDF is copied to report/report.pdf.

Not run here, because they need the development history or files that are not shipped: the commit checks inside
check_results.py and check_figures.py, check_runs.py (it loads model.pt files), and the check of allowlist quotes
against design notes that are not shipped (each allowlist line cites a file and line of this repository instead).
"""
import filecmp
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_report as br  # noqa: E402

PY = sys.executable
GENERATED = ["results/claims.json", "report/numbers.tex", "report/litnumbers.tex"]
HISTORY_FAILS = ("is not an ancestor of HEAD", "cannot compare the code of commits", "is not in the history of HEAD")


def files_of(root):
    paths = list(GENERATED) + sorted(p.relative_to(root).as_posix() for p in (root / "generated").rglob("*")
                                     if p.is_file())
    return paths


def regenerate():
    """Run claims.py on results/, compare with the shipped files, restore them if they differ."""
    keep = Path(tempfile.mkdtemp())
    paths = files_of(ROOT)
    for rel in paths:
        (keep / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, keep / rel)
    ok = br.run([PY, ROOT / "scripts" / "claims.py"], "claims")
    fails = [] if ok else ["claims.py failed"]
    after = files_of(ROOT)
    for rel in sorted(set(paths) | set(after)):
        if rel not in paths:
            fails.append(f"{rel}: claims.py wrote a file that is not shipped")
        elif not (ROOT / rel).exists() or not filecmp.cmp(keep / rel, ROOT / rel, shallow=False):
            fails.append(f"{rel}: regenerated from results/ it differs from the shipped file")
    for rel in paths:  # leave the shipped files as they were
        shutil.copy2(keep / rel, ROOT / rel)
    for rel in set(after) - set(paths):
        (ROOT / rel).unlink()
    shutil.rmtree(keep)
    return fails


def history_free(cmd, label):
    """Run a check that reads commits; its failures about commits of the development repository are ignored."""
    print(f"== {label}: {' '.join(str(c) for c in cmd)}", flush=True)
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    lines = (r.stdout + r.stderr).splitlines()
    fails = [l for l in lines if l.startswith("FAIL") and not any(h in l for h in HISTORY_FAILS)]
    ignored = [l for l in lines if l.startswith("FAIL") and any(h in l for h in HISTORY_FAILS)]
    print("\n".join(lines[-12:]))
    print(f"   {len(ignored)} history failure(s) ignored, {len(fails)} other failure(s)")
    # A finished check ends with "PASS", or with "<n> failures" and exit code 1, n being its FAIL lines. Anything
    # else is a crashed check (a traceback, no output, a wrong exit code) and fails the build.
    n, closing = len(fails) + len(ignored), (lines[-1].strip() if lines else "")
    finished = closing == ("PASS" if n == 0 else f"{n} failures") and r.returncode == (0 if n == 0 else 1)
    crashed = [] if finished else [f"{label}: crashed or did not finish (exit code {r.returncode}, last line "
                                   f"{closing[:80]!r})"]
    return [f"{label}: {l}" for l in fails] + crashed


def main():
    fails = regenerate()
    if fails:
        br.finish(fails)
    if not br.run([PY, ROOT / "scripts" / "design_numbers.py", "--check"], "design_numbers --check"):
        fails.append("design_numbers --check failed")
    fails += history_free([PY, ROOT / "checks" / "check_results.py", "--final"], "check_results --final")
    fails += history_free([PY, ROOT / "checks" / "check_figures.py", "--final"], "check_figures --final")
    for cmd, label in (([PY, ROOT / "checks" / "check_numbers.py"], "check_numbers"),
                       ([PY, ROOT / "checks" / "check_assertions.py"], "check_assertions"),
                       ([PY, ROOT / "checks" / "check_citations.py"], "check_citations"),
                       ([PY, ROOT / "checks" / "check_style.py"], "check_style")):
        if not br.run(cmd, label):
            fails.append(f"{label} failed")
    if fails:
        br.finish(fails)
    tectonic = shutil.which("tectonic")
    if not tectonic:
        br.finish(["tectonic is not installed"])
    tex, build = ROOT / "report" / "report.tex", ROOT / "build" / "report"
    if build.exists():
        shutil.rmtree(build)
    build.mkdir(parents=True)
    if not br.run([tectonic, "-C", "--keep-logs", "--keep-intermediates", "-o", build, tex], "tectonic"):
        fails.append("tectonic failed")
    fails += br.scan_logs(build)
    pdf = build / "report.pdf"
    if not pdf.exists():
        br.finish(fails + [f"{pdf} was not written"])
    text = br.pdf_text(pdf)
    if text is None:
        fails.append("no PDF text: swift (macOS PDFKit) is not available")
    else:
        (build / "report.txt").write_text(text)
        if "??" in text:
            fails.append(f"{pdf.name}: the text holds '??' ({text.count('??')} times)")
        fails += br.final_text_fails(text, pdf, tex, build)
        print(f"PDF text: {len(text)} characters, {text.count('??')} '??'")
    if not fails:
        shutil.copy2(pdf, ROOT / "report" / "report.pdf")
    br.finish(fails, ROOT / "report" / "report.pdf")


if __name__ == "__main__":
    main()
