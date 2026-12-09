"""Build the report and fail on any unchecked number, citation, undefined macro or "??".

  python scripts/build_report.py                         # main, for submission: results/ -> build/report/
  python scripts/build_report.py --draft                 # main, a draft: every page marked DRAFT
  python scripts/build_report.py --results smoke/results --out smoke/dryrun --tex smoke/dryrun/report/test.tex \
      [--seeds 0] [--lit FILE]                           # test run: everything under --out

For submission (main, no --draft), checks/check_results.py --final must pass first (every run finished and
evaluated, every baseline row present), and checks/check_figures.py --final (no draft figure), and the report
sources may hold no \\LitTODO, \\ResultTODO, \\FigTODO or \\CiteTODO. Otherwise the build stops before it writes
anything. The main results build only report/report.tex (the document check_numbers and check_citations read).
After the build, a final PDF may not show DRAFT or TODO, and every number in its text must be a value of a
generated file or the allowlist, or a document position (checks/check_numbers.py check_pdf_text). --draft skips both and prints DRAFT across every page and a line at the top
(a LaTeX shipout hook given on standard input, report/report.tex is not changed); the PDF text must then show it.

A test run copies literature/refs.bib to <out>/report/refs.bib, so its document writes \bibliography{refs}.

Steps, each must pass: scripts/claims.py, checks/check_numbers.py, checks/check_citations.py, then (main build only)
checks/check_style.py (a FAIL stops a build for submission; --draft prints its lines and goes on), then tectonic
(only cached files, no download) on the .tex. The build fails on a tectonic error, and when the LaTeX or BibTeX
log has an undefined control sequence, an undefined reference or citation, a missing claim or literature
number, or a missing database entry. Then the PDF text (macOS PDFKit through checks/pdftext.swift) must not
contain "??", and a main PDF must not contain SMOKE. Without swift, the PDF text step fails. --skip-pdf-text
(log scan only) is for a --draft build or a test run; a build for submission refuses it.
"""
import argparse
import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKS = Path(__file__).resolve().parents[1] / "checks"
PY = sys.executable
# Given to tectonic on standard input before the document, so the document itself is not changed.
DRAFT_HOOK = (r"\AddToHook{shipout/foreground}{\put(0.5\paperwidth,-0.5\paperheight){\makebox(0,0){\fontsize{80}{80}"
              r"\selectfont\ifdefined\color\color[gray]{0.8}\fi\ifdefined\rotatebox\rotatebox[origin=c]{45}{DRAFT}"
              r"\else DRAFT\fi}}\put(0.5\paperwidth,-2.2em)"
              r"{\makebox(0,0){\normalsize\bfseries DRAFT: checks/check\_results.py -{}-final has not passed}}}")
LOG_PATTERNS = [
    (r"Undefined control sequence", "undefined control sequence"),
    (r"LaTeX Warning: Reference .* undefined", "undefined reference"),
    (r"LaTeX Warning: Citation .* undefined", "undefined citation"),
    (r"There were undefined references", "undefined references"),
    (r"Package (?:numbers|litnumbers) (?:Warning|Error)", "missing or rule-failing claim, or literature number"),
    (r"Warning--I didn't find a database entry", "BibTeX: no database entry"),
    (r"^! ", "TeX error"),
]


def run(cmd, label):
    print(f"== {label}: {' '.join(str(c) for c in cmd)}", flush=True)
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if out:
        print("\n".join(out.splitlines()[-40:]))
    return r.returncode == 0


def scan_logs(build):
    fails = []
    for log in sorted(build.glob("*.log")) + sorted(build.glob("*.blg")):
        text = log.read_text(errors="replace")
        for pattern, what in LOG_PATTERNS:
            for m in re.finditer(pattern, text, re.M):
                line = text[m.start():text.find("\n", m.start())]
                fails.append(f"{log.name}: {what}: {line.strip()[:160]}")
    return fails


def pdf_text(pdf):
    swift = shutil.which("swift")
    if not swift:
        return None
    r = subprocess.run([swift, str(CHECKS / "pdftext.swift"), str(pdf)], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(ROOT / "results"))
    p.add_argument("--out", default=None, help="test runs: the folder for every output")
    p.add_argument("--tex", default=None, help="default report/report.tex (main); a test run must name its file")
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--lit", default=None)
    p.add_argument("--skip-pdf-text", action="store_true")
    p.add_argument("--draft", action="store_true", help="build before the results are final; every page is marked DRAFT")
    a = p.parse_args(argv)
    sys.path.insert(0, str(ROOT / "scripts"))
    import claims

    main = claims.main_results(a.results, ROOT)
    if a.skip_pdf_text and main and not a.draft:
        raise SystemExit("--skip-pdf-text is not allowed in a build for submission: the PDF text checks (DRAFT, TODO, "
                         "'??', every number) are the last guard. Use --draft, or run the build on a machine with swift")
    claim_cmd = [PY, ROOT / "scripts" / "claims.py", "--results", a.results]
    if main:
        if a.out or a.seeds or a.lit:
            raise SystemExit("--out, --seeds and --lit mark a test run: the main results/ build report/report.tex")
        tex, build = Path(a.tex or ROOT / "report" / "report.tex"), ROOT / "build" / "report"
        if tex.resolve() != (ROOT / "report" / "report.tex").resolve():
            raise SystemExit(f"--tex {a.tex}: the main results build only report/report.tex, the document the "
                             f"checks read")
        numbers_cmd = [PY, ROOT / "checks" / "check_numbers.py"]
        cite_cmd = [PY, ROOT / "checks" / "check_citations.py"]
        style_cmd = [PY, ROOT / "checks" / "check_style.py"]
        if not a.draft:
            gate = [([PY, CHECKS / "check_results.py", "--final", "--results", a.results, "--runs_dir", ROOT / "runs"],
                     "check_results --final"), ([PY, CHECKS / "check_figures.py", "--final", "--root", ROOT],
                                                "check_figures --final"),
                    ([PY, CHECKS / "check_assertions.py", "--root", ROOT], "check_assertions")]
            stopped = [f"not for submission: {label} fails (use --draft for a draft marked DRAFT)"
                       for cmd, label in gate if not run(cmd, label)]
            stopped += [f"not for submission: {path}:{line}: \\{marker} is open (use --draft for a draft)"
                        for path, line, marker in number_check().todo_uses(ROOT)]
            if stopped:
                return finish(stopped)
    else:
        if not (a.out and a.tex):
            raise SystemExit("a test run needs --out DIR and --tex FILE (under DIR/report/)")
        out = Path(a.out)
        tex, build = Path(a.tex), out / "build"
        if claims.inside_main_folder(out) or claims.inside_main_folder(tex):
            raise SystemExit("a test run may not write into or build from a main folder")
        if not tex.resolve().is_relative_to((out / "report").resolve()):
            raise SystemExit(f"--tex must be under {out / 'report'}, where the test numbers are")
        # one literature file for all three steps: the checks run with --root <out>, which has no literature/
        lit = ["--lit", a.lit or ROOT / "literature" / "lit_claims.tsv"]
        claim_cmd += ["--out", out] + (["--seeds", *map(str, a.seeds)] if a.seeds else []) + lit
        numbers_cmd = [PY, ROOT / "checks" / "check_numbers.py", "--root", out, "--results", a.results,
                       "--claims", out / "claims.json", "--smoke"] + lit
        (out / "report").mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / "literature" / "refs.bib", out / "report" / "refs.bib")  # test copy: \bibliography{refs}
        cite_cmd = [PY, ROOT / "checks" / "check_citations.py", "--root", out, "--smoke",
                    "--bib", out / "report" / "refs.bib"] + lit
    fails = []
    if main:  # style: a FAIL stops a build for submission; a draft only prints it
        if not run(style_cmd, "check_style") and not a.draft:
            fails.append("check_style failed")
    for cmd, label in ((claim_cmd, "claims"), (numbers_cmd, "check_numbers"), (cite_cmd, "check_citations")):
        if not run(cmd, label):
            fails.append(f"{label} failed")
    if fails:
        return finish(fails)
    tectonic = shutil.which("tectonic")
    if not tectonic:
        return finish(["tectonic is not installed"])
    if build.exists():
        shutil.rmtree(build)
    build.mkdir(parents=True)
    if a.draft:
        ok = run_draft(tectonic, tex, build)
    else:
        ok = run([tectonic, "-C", "--keep-logs", "--keep-intermediates", "-o", build, tex], "tectonic")
    if not ok:
        fails.append("tectonic failed")
    fails += scan_logs(build)
    pdf = build / (tex.stem + ".pdf")
    if pdf.exists():
        text = pdf_text(pdf)
        if text is None:
            if not a.skip_pdf_text:
                fails.append("no PDF text: swift (macOS PDFKit) is not available" + (
                    "" if main and not a.draft else "; rerun with --skip-pdf-text to rely on the log scan only"))
            else:
                print("PDF text not checked: swift is not available")
        else:
            (build / (tex.stem + ".txt")).write_text(text)
            if "??" in text:
                fails.append(f"{pdf.name}: the text holds '??' ({text.count('??')} times)")
            if main and "SMOKE" in text:
                fails.append(f"{pdf.name}: the text holds SMOKE")
            if a.draft and "DRAFT" not in text:
                fails.append(f"{pdf.name}: built with --draft, but the text shows no DRAFT mark")
            if main and not a.draft:
                fails += final_text_fails(text, pdf, tex, build)
            print(f"PDF text: {len(text)} characters, {text.count('??')} '??'")
    elif not fails:
        fails.append(f"{pdf} was not written")
    return finish(fails, pdf)


def number_check():
    spec = importlib.util.spec_from_file_location("check_numbers_for_build", CHECKS / "check_numbers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def final_text_fails(text, pdf, tex, build):
    """A PDF for submission: no DRAFT mark (a draft figure), no TODO box, and no number without a source."""
    fails = [f"{pdf.name}: the text holds {word}" for word in ("DRAFT", "TODO") if word in text]
    cn = number_check()
    figure_texts = []
    for f in cn.source_files(ROOT):
        if f.suffix.lower() in (".tex", ".sty", ".cls") and f.relative_to(ROOT).parts[0] == "report":
            for m in cn.GRAPHICS.finditer(cn.strip_tex_comments(f.read_text(errors="replace"))):
                for path in cn.resolve_local(f, m.group(1).strip(), cn.GRAPHIC_SUFFIXES):
                    if path.suffix.lower() == ".pdf":
                        figure_texts.append(pdf_text(path) or "")
    aux, bbl = (build / (tex.stem + sfx) for sfx in (".aux", ".bbl"))
    return fails + cn.check_pdf_text(text, ROOT, ROOT / "checks" / "literal_allowlist.txt",
                                     aux.read_text(errors="replace") if aux.exists() else "",
                                     bbl.read_text(errors="replace") if bbl.exists() else "", figure_texts, pdf.name)


def run_draft(tectonic, tex, build):
    """tectonic on standard input (the DRAFT hook, then the document), from the folder of the document so its
    relative paths hold; the outputs, named texput.*, are renamed to the name of the document."""
    source = DRAFT_HOOK + "\n\\input{" + tex.name + "}\n"
    cmd = [tectonic, "-C", "--keep-logs", "--keep-intermediates", "-o", build.resolve(), "-"]
    print(f"== tectonic (draft): {' '.join(str(c) for c in cmd)} < DRAFT hook + \\input{{{tex.name}}}", flush=True)
    r = subprocess.run([str(c) for c in cmd], input=source, cwd=tex.parent, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if out:
        print("\n".join(out.splitlines()[-40:]))
    for f in build.glob("texput.*"):
        f.rename(build / (tex.stem + f.suffix))
    return r.returncode == 0


def finish(fails, pdf=None):
    for f in fails:
        print("FAIL", f)
    print("PASS" + (f": {pdf}" if pdf else "") if not fails else f"{len(fails)} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
