"""The words of the report, checked against results/claims.json.

  python checks/check_assertions.py [--root .] [--tsv checks/text_assertions.tsv] [--tex report/report.tex]

checks/text_assertions.tsv has one row per sentence of the report that states a sign, an SNR range, a count, a
quantifier ("every", "almost every", "minority", "few", "all but one") or an extreme macro. Four columns, separated
by a TAB; the first line is the header; a line that starts with # is a comment:

  id <TAB> sentence substring <TAB> claim family <TAB> expected

  sentence substring  one whole sentence of report/report.tex, as the sentence splitter of this check cuts it
                      (the one that finds uncovered sentences), macros as written, white space not compared. A
                      part of a sentence fails: every scope word (k/n, channel, model, side) is then inside the
                      checked text. A sentence with two claims has two rows with the same sentence.
  claim family        a regex, matched in full against the claim id without its SNR word (scripts/claims.py
                      REGISTRY): GainMinusLossCEightNOne matches GainMinusLossCEightNOneZero, ...Two, and so on.
  expected            conditions separated by ";" (no ";" inside a reason):
    pass+ at SNR {0..10}           the claims of each family that pass the rule with a positive mean are exactly
    pass- at SNR {2, 4, 8..20}     this set (a..b: every grid point of the family from a to b). Same for fail.
    pass+ at SNR {10..20} subset ok (reason)
                                   the sentence names only part of the true set (a lower bound, "at least"). Without
                                   "subset ok (reason)", a set that is a strict subset of the true set fails.
    no pass+ at SNR {0..4}         no claim of that sign in the set.
    isolated pass+ at SNR {0}      the claim passes and no neighbouring grid point is clear, of either sign (the
                                   definition in Methods).
    mixed at SNR {0..20}           the per-seed values: seeds+ (all seeds positive), seeds-, mixed (signs differ):
                                   "seeds+ at SNR {..}", "seeds- at SNR {..}", "mixed at SNR {..}".
    all pass+ [over SNR {..}]      every claim (of the SNRs) in every matching family; also all pass-, all fail and
                                   all pass (either sign).
    count pass+ = 17 [over SNR {..}]   the number of such claims over all matching families; also pass-, fail, pass.
    minority pass                  fewer than half of the claims pass; majority pass-: more than half of the passes.
    peak at SNR {0..2}             the largest value of each family is at one of these SNRs.
    decreasing in n                the value falls as N grows, at every SNR and every other parameter.
    none (reason)                  the sentence states no data fact (a definition or a legend); it only counts as
                                   covered. The family is not read.
    min = <ClaimId> [over SNR {..}]    the smallest (max: the largest) value of the matching claims is that claim.
    snr of <ClaimId> = 10          the claim is in a matching family and has this SNR.
  Every <ClaimId> named must be written as \\<ClaimId> in the sentence substring.

The claim rule is the one of scripts/claims.py (passes_rule on the per-seed values), not a copy of it. Fails when
  - a substring is not in the report, or more than one row has the same id;
  - an expected condition does not hold, or a row is malformed, or its family matches no claim;
  - a substring is not a whole sentence, or a row's sentence does not fit its family: CEight needs 1/12 and
    CSixteen 1/6, in the sentence or, when the sentence names no k/n, in the nearest earlier sentence of the same
    paragraph that names one (SCOPE_LOOKBACK = 1 limits this to the sentence before); a family with Awgn must not sit in a sentence about fading or Rayleigh, one with Ray needs "fading" or
    "Rayleigh" and no "AWGN", one with Inst no "AWGN"; Robust, Inst, Adj in the family need \\kind{robust},
    \\kind{inst}, \\kind{adj} in the sentence or the one before it when that text names any model, and the sentence
    must not name \\kind{robust} or \\kind{inst} that the family lacks;
  - a sentence of the abstract, the results or the conclusion that holds a sign, a range, a count or a quantifier
    word is covered by no row (coverage: a reworded sentence needs a row).
"""
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("seeds+", "seeds-", "mixed")
HEADER = ("id", "sentence substring", "claim family", "expected")

# Words that make a sentence a statement about the data: sign, range, count, quantifier, extreme.
TRIGGER = re.compile(
    r"\b(positive|negative|every|almost every|minority|few|all but|mostly|isolated|at least|at most|up to|only at|"
    r"only as|only in|only where|smallest|largest|lies between|passes|fails|no claimable|claimable|"
    r"clear|never|any|beats|cuts|higher|less|more)\b|"
    r"SNRs? of [-$\d]|\b(one|two|three|four|five|six|seven|eight|nine|ten|sixteen|thirty-two|sixty-four) "
    r"(pilots?|points?|SNRs?|models?)\b", re.I)


def load_claims_module(root=ROOT):
    spec = importlib.util.spec_from_file_location("claims_for_assertions", Path(root) / "scripts" / "claims.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def strip_comments(raw):
    return re.sub(r"(?<!\\)%[^\n]*", "", raw)


def squash(text):
    return re.sub(r"\s+", " ", text).strip()


class Data:
    """claims.json read with the claim rule of scripts/claims.py: one record per claim that has an SNR."""

    def __init__(self, root, claims_path=None):
        self.module = load_claims_module(ROOT)
        path = Path(claims_path) if claims_path else Path(root) / "results" / "claims.json"
        self.stored = {c["id"]: c for c in json.loads(path.read_text())["claims"]}
        self.errors, self.records, self.families = [], {}, {}
        for spec in self.module.REGISTRY:
            for p, cid in self.module.expand(spec):
                if "snr" not in p:
                    continue
                c = self.stored.get(cid)
                suffix = self.module.word("snr", p["snr"])
                if c is None or not cid.endswith(suffix):
                    self.errors.append(f"claims.json: no claim {cid}")
                    continue
                self.records[cid] = rec = self.record(c, float(p["snr"]), cid[:-len(suffix)], p)
                self.families.setdefault(rec["family"], []).append(rec)

    def record(self, c, snr, family, p):
        values = list(c["per_seed"].values()) if c.get("per_seed") else []
        status = "none"
        if c.get("value") is not None and c.get("passes_rule") is not None:
            ok = self.module.passes_rule(values)
            if ok != c["passes_rule"]:
                self.errors.append(f"claims.json: {c['id']} stores passes_rule {c['passes_rule']}, "
                                   f"claims.passes_rule gives {ok}")
            status = ("pass+" if c["value"] > 0 else "pass-") if ok else "fail"
        signs = {v > 0 for v in values}
        seeds = "none" if not values else ("seeds+" if signs == {True} else "seeds-" if signs == {False} else "mixed")
        return dict(id=c["id"], family=family, snr=snr, value=c.get("value"), status=status, seeds=seeds, p=p)

    def match(self, family_rx):
        rx = re.compile(family_rx)
        return {f: recs for f, recs in sorted(self.families.items()) if rx.fullmatch(f)}


def parse_set(text, grid):
    """'{0..10}', '{0, 2, 8..20}', '{-5..-1}', '{}' -> a set of grid SNRs."""
    m = re.fullmatch(r"\{([^{}]*)\}", text.strip())
    if not m:
        raise ValueError(f"{text!r} is not an SNR set like {{0..10}} or {{0, 2, 8..20}}")
    out = set()
    for part in filter(None, (p.strip() for p in m.group(1).split(","))):
        r = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*\.\.\s*(-?\d+(?:\.\d+)?)", part)
        if r:
            lo, hi = float(r.group(1)), float(r.group(2))
            out |= {s for s in grid if lo <= s <= hi}
        elif re.fullmatch(r"-?\d+(?:\.\d+)?", part):
            if float(part) not in grid:
                raise ValueError(f"SNR {part} is not a grid point of the family")
            out.add(float(part))
        else:
            raise ValueError(f"cannot read {part!r} in an SNR set")
    return out


def fmt(snrs):
    return "{" + ", ".join(f"{s:g}" for s in sorted(snrs)) + "}"


def evaluate(cond, data, family_rx, sentence):
    """Returns a list of failure texts for one condition."""
    if re.fullmatch(r"none \([^()]+\)", cond.strip()):
        return []
    fams = data.match(family_rx)
    if not fams:
        return [f"the family {family_rx!r} matches no claim"]
    allrecs = [r for recs in fams.values() for r in recs]
    cond = cond.strip()
    reason = None
    m = re.search(r"\s+subset ok \(([^()]+)\)\s*$", cond)
    if m:
        reason, cond = m.group(1).strip(), cond[:m.start()]
    over = None
    m = re.search(r"\s+over SNR (\{[^{}]*\})\s*$", cond)
    if m:
        over, cond = m.group(1), cond[:m.start()]
    scope = allrecs
    if over is not None:
        keep = parse_set(over, {r["snr"] for r in allrecs})
        scope = [r for r in allrecs if r["snr"] in keep]

    def named(cid):
        out = []
        if f"\\{cid}" not in sentence:
            out.append(f"\\{cid} is not written in the sentence")
        return out

    def has(r, kind):
        return r["status"] in ("pass+", "pass-") if kind == "pass" else r["seeds" if kind in SEEDS else "status"] == kind

    m = re.fullmatch(r"(no )?(isolated )?(pass\+|pass-|fail|seeds\+|seeds-|mixed) at SNR (\{[^{}]*\})", cond)
    if m:
        no, iso, kind, text = m.groups()
        out = []
        for f, recs in fams.items():
            grid = sorted({r["snr"] for r in recs})
            want = parse_set(text, set(grid))
            true = {r["snr"] for r in recs if has(r, kind)}
            clear = {r["snr"] for r in recs if has(r, "pass")}
            if no:
                if want & true:
                    out.append(f"{f}: {kind} at {fmt(want & true)}, the sentence says none")
            elif iso:
                for s in sorted(want):
                    i = grid.index(s)
                    nb = [grid[j] for j in (i - 1, i + 1) if 0 <= j < len(grid)]
                    if s not in true:
                        out.append(f"{f}: SNR {s:g} does not pass ({kind})")
                    elif any(n in clear for n in nb):
                        out.append(f"{f}: SNR {s:g} is not isolated: a neighbouring SNR is clear (either sign)")
            elif want == true:
                continue
            elif not want <= true:
                out.append(f"{f}: {kind} claimed at {fmt(want - true)}, which do not hold; true set {fmt(true)}")
            elif reason is None:
                out.append(f"{f}: INCOMPLETE: {kind} also at {fmt(true - want)}; true set {fmt(true)}; "
                           f"add them or write 'subset ok (reason)'")
        return out
    m = re.fullmatch(r"all (pass\+|pass-|fail|pass)", cond)
    if m:
        bad = [r for r in scope if not has(r, m.group(1))]
        return [f"not every claim is {m.group(1)}: {len(bad)} of {len(scope)} differ, for example "
                f"{bad[0]['id']} ({bad[0]['status']})"] if bad else []
    m = re.fullmatch(r"(minority|majority) (pass\+|pass-|pass)", cond)
    if m:  # minority: fewer than half of the claims; majority: more than half of the passing claims
        kind = m.group(2)
        n = sum(has(r, kind) for r in scope)
        total = len(scope) if m.group(1) == "minority" else sum(has(r, "pass") for r in scope)
        ok = 2 * n < total if m.group(1) == "minority" else 2 * n > total
        return [] if ok else [f"{n} of {total}: {kind} is not a {m.group(1)}"]
    m = re.fullmatch(r"count (pass\+|pass-|fail|pass) = (\d+)", cond)
    if m:
        n = sum(has(r, m.group(1)) for r in scope)
        return [f"count {m.group(1)} is {n}, the row says {m.group(2)}"] if n != int(m.group(2)) else []
    m = re.fullmatch(r"peak at SNR (\{[^{}]*\})", cond)
    if m:  # the largest value of each family lies at one of these SNRs
        out = []
        for f, recs in fams.items():
            want = parse_set(m.group(1), {r["snr"] for r in recs})
            top = max((r for r in recs if r["value"] is not None), key=lambda r: r["value"])
            if top["snr"] not in want:
                out.append(f"{f}: the largest value is at SNR {top['snr']:g}, not in {fmt(want)}")
        return out
    if cond == "decreasing in n":  # at every SNR and every other parameter, the value falls as N grows
        groups = {}
        for r in scope:
            groups.setdefault((r["snr"], tuple(sorted((k, str(v)) for k, v in r["p"].items() if k not in ("n", "snr")))),
                              []).append(r)
        bad = []
        for key, rs in groups.items():
            vals = [r["value"] for r in sorted(rs, key=lambda r: r["p"]["n"])]
            if len(vals) < 2 or any(a <= b for a, b in zip(vals, vals[1:])):
                bad.append(key[0])
        return [f"the value does not fall as N grows at {len(bad)} of {len(groups)} groups, "
                f"for example at SNR {bad[0]:g}"] if bad else []
    m = re.fullmatch(r"(min|max) = ([A-Za-z]+)", cond)
    if m:
        rows = [r for r in scope if r["value"] is not None]
        pick = (min if m.group(1) == "min" else max)(rows, key=lambda r: r["value"]) if rows else None
        out = named(m.group(2))
        if pick is None or pick["id"] != m.group(2):
            out.append(f"the {m.group(1)} is {pick and pick['id']} ({pick and pick['value']:.5g}), "
                       f"not {m.group(2)}")
        return out
    m = re.fullmatch(r"snr of ([A-Za-z]+) = (-?\d+(?:\.\d+)?)", cond)
    if m:
        rec = data.records.get(m.group(1))
        out = named(m.group(1))
        if rec is None:
            return out + [f"{m.group(1)} is not a claim with an SNR"]
        if rec["family"] not in fams:
            out.append(f"{m.group(1)} is in family {rec['family']}, not in {family_rx!r}")
        if rec["snr"] != float(m.group(2)):
            out.append(f"{m.group(1)} is at SNR {rec['snr']:g}, the row says {m.group(2)}")
        return out
    raise ValueError(f"cannot read the condition {cond!r}")


def read_rows(tsv):
    rows, fails, header = [], [], False
    for i, line in enumerate(Path(tsv).read_text().splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if tuple(p.strip() for p in parts) == HEADER:
            header = True
            continue
        if not header:
            fails.append(f"{tsv}:{i}: the first line after the comments must be the header {' <TAB> '.join(HEADER)}")
            header = True
        if len(parts) != 4 or not all(p.strip() for p in parts):
            fails.append(f"{tsv}:{i}: needs four TAB-separated fields {HEADER}")
            continue
        rows.append((i, *[p.strip() for p in parts]))
    return rows, fails


def flat(raw):
    """The report text without comments, white space squashed to one space; a blank line becomes \\x02."""
    t = re.sub(r"\n[ \t]*\n\s*", "\x02", strip_comments(raw))
    return re.sub(r" ?\x02 ?", "\x02", re.sub(r"\s+", " ", t)).strip()


SCOPES = (r"\\begin\{abstract\}(.*?)\\end\{abstract\}",
          r"\\section\{Results\}(.*?)(?=\\section\{|\\bibliographystyle)",
          r"\\section\{Conclusion\}(.*?)(?=\\bibliographystyle|\\section\{)")


def split_sentences(text):
    """The sentences of the abstract, the results and the conclusion: dicts with a, b (span in text), s (the sentence)
    and para (a paragraph number: blank lines, figure environments, \\paragraph and \\subsection end a paragraph)."""
    out, para = [], 0
    for pattern in SCOPES:
        m = re.search(pattern, text, re.S)
        if not m:
            continue
        body, base = m.group(1), m.start(1)
        # headings, figure environments and blank lines end a sentence; positions stay the same
        marked = re.sub(r"\s*\\(?:begin|end)\{figure\*?\}|\\(?:paragraph|subsection)\{[^{}]*\}|\x02",
                        lambda g: "\0" * len(g.group()), body)
        for chunk in re.finditer(r"[^\0]+", marked):
            para += 1
            for s in re.finditer(r".+?(?:[.!?]\}?(?=\s+(?:[A-Z\\$]|\d))|$)", chunk.group(), re.S):
                sentence = s.group().strip()
                if sentence:
                    a = base + chunk.start() + s.start()
                    out.append(dict(a=a, b=base + chunk.start() + s.end(), s=sentence, para=para))
    return out


def uncovered(text, covered):
    """Sentences with a trigger word and no row. text is the output of flat(); covered is a list of spans."""
    return [x["s"] for x in split_sentences(text)
            if TRIGGER.search(x["s"]) and not any(a < x["b"] and x["a"] < b for a, b in covered)]


RATIOS = {"CEight": r"(?<![\d/])1/12(?!\d)", "CSixteen": r"(?<![\d/])1/6(?!\d)"}
FADING = re.compile(r"fading|Rayleigh", re.I)


SCOPE_LOOKBACK = None   # sentences back in the paragraph to find a k/n; 1 = only the sentence before; None = to the paragraph start


def ratio_of(sent):
    return {k for k, rx in RATIOS.items() if re.search(rx, sent)}


def scope_fails(rx, sent, prev, before=()):
    """The scope words of a row's family against its sentence and the sentence before it (same paragraph). A k/n that
    the sentence does not name is the one of the nearest earlier sentence of the paragraph that names one
    (SCOPE_LOOKBACK); the channel and the model are looked up in the sentence before only. before: earlier
    sentences of the paragraph, nearest first."""
    out, ctx = [], sent + " " + (prev or "")
    here = [k for k in RATIOS if k in rx]
    if len(here) == 1:
        k, name = here[0], "1/12" if here[0] == "CEight" else "1/6"
        own = ratio_of(sent)
        if own:
            if k not in own:
                out.append(f"the family {rx!r} is {name}, the sentence names the other k/n")
        else:
            near = next((r for r in map(ratio_of, tuple(before)[:SCOPE_LOOKBACK]) if r), set())
            if k not in near:
                out.append(f"the family {rx!r} is {name}, but the sentence names no k/n and the "
                           f"{'sentences' if SCOPE_LOOKBACK != 1 else 'sentence'} before it in the paragraph "
                           f"{'name ' + '/'.join(sorted(near)) if near else 'name none'}")
    if "Awgn" in rx and FADING.search(sent):
        out.append(f"the family {rx!r} is AWGN, the sentence is about fading")
    if ("Ray" in rx or "Inst" in rx) and re.search(r"AWGN", sent):
        out.append(f"the family {rx!r} is a fading family, the sentence says AWGN")
    if "Ray" in rx and not FADING.search(ctx):
        out.append(f"the family {rx!r} is Rayleigh, but neither this sentence nor the one before it says fading")
    kinds = set(re.findall(r"\\kind\{([a-z]+)\}", ctx))
    for name, kind in (("Adj", "adj"), ("Robust", "robust"), ("Inst", "inst")):
        if name in rx and kinds and kind not in kinds:
            out.append(f"the family {rx!r} names {kind}, but \\kind{{{kind}}} is not in this sentence or the one before it")
        if name not in rx and kind != "adj" and kind in set(re.findall(r"\\kind\{([a-z]+)\}", sent)):
            out.append(f"the sentence names \\kind{{{kind}}}, the family {rx!r} does not")
    return out


def check(root=ROOT, tsv=None, tex=None, claims_path=None):
    root = Path(root)
    tsv = Path(tsv) if tsv else root / "checks" / "text_assertions.tsv"
    tex = Path(tex) if tex else root / "report" / "report.tex"
    fails = []
    if not tsv.exists():
        return [f"{tsv}: missing"]
    rows, fails = read_rows(tsv)
    text = flat(tex.read_text())
    sents = split_sentences(text)
    data = Data(root, claims_path)
    fails += data.errors
    seen, covered = set(), []
    for line, rid, needle, family_rx, expected in rows:
        where = f"{tsv.name}:{line} [{rid}]"
        if rid in seen:
            fails.append(f"{where}: the id is used twice")
        seen.add(rid)
        needle = squash(needle)
        hits = [i for i, x in enumerate(sents) if x["s"] == needle]
        if not hits:
            part = " (it is only part of a sentence: a row holds one whole sentence)" if needle in text else ""
            fails.append(f"{where}: the sentence is not in {tex.name} as a whole sentence{part}: {needle[:80]!r}")
            continue
        covered += [(sents[i]["a"], sents[i]["b"]) for i in hits]
        try:
            re.compile(family_rx)
            if not re.fullmatch(r"none \([^()]+\)", expected.strip()) and family_rx != "-":
                for i in hits:
                    before = lambda i: [sents[j]["s"] for j in range(i - 1, -1, -1) if sents[j]["para"] == sents[i]["para"]]
                    prev = sents[i - 1]["s"] if i and sents[i - 1]["para"] == sents[i]["para"] else None
                    fails += [f"{where}: {msg}" for msg in scope_fails(family_rx, needle, prev, before(i))]
            for cond in expected.split(";"):
                for msg in evaluate(cond, data, family_rx, needle):
                    fails.append(f"{where}: {msg}")
        except (ValueError, re.error) as e:
            fails.append(f"{where}: {e}")
    for sentence in uncovered(text, covered):
        fails.append(f"{tex.name}: no row of {tsv.name} covers this sentence: {sentence[:110]!r}")
    return fails


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--tsv", default=None)
    p.add_argument("--tex", default=None)
    p.add_argument("--claims", default=None)
    a = p.parse_args(argv)
    fails = check(a.root, a.tsv, a.tex, a.claims)
    for f in fails:
        print("FAIL", f)
    print("PASS" if not fails else f"{len(fails)} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
