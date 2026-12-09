"""Every citation and every literature number in the report rests on a checked source.

  python checks/check_citations.py [--root .] [--bib literature/refs.bib] [--lit literature/lit_claims.tsv]

Fails when:
  - a \\cite (any variant) key in report/ is not in literature/refs.bib, or its note field does not start with
    VERIFIED. A note that starts with PARTLY passes with a warning (the entry says what was not checked);
  - \\nocite{*}, \\begin{thebibliography} or \\bibitem is used (hand-made references), or \\bibliography /
    \\addbibresource names a file other than literature/refs.bib;
  - a \\Lit<Id> macro (report/ .tex, poster/ and slides/ .tex .md .html) or data-lit="Lit<Id>" is not a row of
    literature/lit_claims.tsv, its status is not CONFIRMED or PLOT-READ, or its key is not a VERIFIED (or PARTLY,
    with a warning) entry of refs.bib;
  - report/litnumbers.tex differs from what scripts/claims.py writes from the TSV.
Warns on each \\LitTODO marker (a sentence about other work that has no confirmed row yet).
Exit code 1 on any failure.
"""
import argparse
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CITE = re.compile(r"\\(?:[A-Za-z]*cite[a-zA-Z]*|cite)\*?\s*(?:\[[^\]]*\]\s*){0,2}\{([^}]*)\}")
LIT = re.compile(r"\\(Lit[A-Za-z]+)|data-lit\s*=\s*\"(Lit[A-Za-z]+)\"")


def load_claims_module():
    spec = importlib.util.spec_from_file_location("claims_for_cite", ROOT / "scripts" / "claims.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def field(body, name):
    m = re.search(r"\b" + name + r"\s*=\s*\{", body, re.I)
    if not m:
        return None
    depth, i = 0, m.end() - 1
    for j in range(i, len(body)):
        depth += {"{": 1, "}": -1}.get(body[j], 0)
        if depth == 0:
            return " ".join(body[i + 1:j].split())
    return None


def read_bib(path):
    """{key: note or None}."""
    text = Path(path).read_text()
    text = re.sub(r"(?m)^\s*%.*$", "", text)
    out = {}
    starts = [m for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text)]
    for m, nxt in zip(starts, starts[1:] + [None]):
        if m.group(1).lower() in ("comment", "string", "preamble"):
            continue
        body = text[m.end():nxt.start() if nxt else len(text)]
        out[m.group(2)] = field(body, "note")
    return out


def status(note):
    if not note:
        return "none"
    return "VERIFIED" if note.startswith("VERIFIED") else "PARTLY" if note.startswith("PARTLY") else "other"


def strip_comments(text):
    return re.sub(r"(?<!\\)%.*", "", text)


def check(root, bib, lit_path=None, smoke=False):
    root, fails, warns = Path(root), [], []
    claims = load_claims_module()
    entries = read_bib(bib) if Path(bib).exists() else {}
    if not Path(bib).exists():
        fails.append(f"{bib} does not exist")
    lit_path = Path(lit_path) if lit_path else root / "literature" / "lit_claims.tsv"
    try:
        lit_rows = claims.read_lit(lit_path)
    except SystemExit as e:
        fails.append(str(e))
        lit_rows = None
    lit = {"Lit" + r["claim_id"]: r for r in lit_rows or []}

    def cited(key, where):
        st = status(entries.get(key)) if key in entries else "absent"
        if st == "absent":
            fails.append(f"{where}: \\cite key {key!r} is not in {Path(bib).name}")
        elif st == "PARTLY":
            warns.append(f"{where}: {key} is only PARTLY verified: {entries[key]}")
        elif st != "VERIFIED":
            fails.append(f"{where}: {key} is not VERIFIED in {Path(bib).name} (note: {entries[key]!r})")

    tex_files = sorted(p for p in (root / "report").rglob("*.tex") if "build" not in p.relative_to(root).parts)
    for f in tex_files:
        rel = f.relative_to(root)
        text = strip_comments(f.read_text(errors="replace"))
        for m in CITE.finditer(text):
            for key in (k.strip() for k in m.group(1).split(",")):
                if key == "*":
                    fails.append(f"{rel}: \\nocite{{*}} would cite every entry, checked or not")
                elif key:
                    cited(key, f"{rel}:{text.count(chr(10), 0, m.start()) + 1}")
        if re.search(r"\\begin\s*\{thebibliography\}|\\bibitem\b", text):
            fails.append(f"{rel}: hand-made references (thebibliography, \\bibitem): cite from {Path(bib).name}")
        for m in re.finditer(r"\\(bibliography|addbibresource)\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}", text):
            for name in (n.strip() for n in m.group(2).split(",")):
                target = (f.parent / name)
                target = target if target.suffix == ".bib" else target.with_name(target.name + ".bib")
                if target.resolve() != Path(bib).resolve():
                    fails.append(f"{rel}: \\{m.group(1)}{{{name}}} is not {bib}")

    sources = list(tex_files)
    for folder in ("poster", "slides"):
        sources += sorted(p for p in (root / folder).rglob("*") if p.is_file() and p.suffix.lower() in
                          (".tex", ".md", ".html", ".htm", ".svg") and "generated" not in p.parts)
    for f in sources:
        if f.name == "litnumbers.tex" and f.parent == root / "report":
            continue
        rel = f.relative_to(root)
        text = strip_comments(f.read_text(errors="replace")) if f.suffix == ".tex" else f.read_text(errors="replace")
        for m in LIT.finditer(text):
            name = m.group(1) or m.group(2)
            if name == "LitMissing":
                continue
            if name == "LitTODO" and re.search(r"(?:command|def)\s*\{?\s*$", text[max(0, m.start() - 20):m.start()]):
                continue  # its definition
            if name == "LitTODO":  # the marker of a sentence about other work without a row yet
                warns.append(f"{rel}:{text.count(chr(10), 0, m.start()) + 1}: \\LitTODO marker: no confirmed row yet")
                continue
            row = lit.get(name)
            if row is None:
                fails.append(f"{rel}: {name} is not a row of {lit_path.name}")
            elif row["status"] not in claims.LIT_STATUS:
                fails.append(f"{rel}: {name} has status {row['status']!r}, not CONFIRMED or PLOT-READ")
            else:
                cited(row["key"], f"{rel}: {name}")

    litnum = root / "report" / "litnumbers.tex"
    smoke_tag = None
    if smoke and litnum.exists():
        m = re.search(r"^% SMOKE: test output, from (.*)\. Never copy", litnum.read_text(), re.M)
        smoke_tag = m.group(1) if m else None
    if litnum.exists() and litnum.read_text() != claims.litnumbers_tex(lit_rows, smoke_tag):
        fails.append(f"report/litnumbers.tex differs from {lit_path.name}: run scripts/claims.py")
    if not smoke and litnum.exists() and "SMOKE" in litnum.read_text():
        fails.append("report/litnumbers.tex is a SMOKE test output")
    return fails, warns


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--bib", default=str(ROOT / "literature" / "refs.bib"))
    p.add_argument("--lit", default=None, help="default <root>/literature/lit_claims.tsv")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    fails, warns = check(a.root, a.bib, a.lit, a.smoke)
    for w in warns:
        print("WARN", w)
    for f in fails:
        print("FAIL", f)
    print("PASS" if not fails else f"{len(fails)} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
