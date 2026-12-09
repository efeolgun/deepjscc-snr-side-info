"""Style check for the report: report/report.tex and every .tex it inputs (not numbers.tex, litnumbers.tex,
design.tex).

  python checks/check_style.py [--root .] [--allowlist checks/style_allowlist.txt] [--tex FILE]

The TeX is reduced to sentences of plain text with the functions of checks/check_numbers.py (comment stripping,
layout blanking, plain_tex, sentence breaks at paragraphs, headings and captions). Here the reduction also: makes a
math group ($..$, \\(..\\), \\[..\\], equation and align environments) one word; removes \\cite and \\ref with their
notes; keeps captions; drops tabular and TikZ bodies, the preamble and the bibliography; and counts a generated
number macro (\\GainAdjConst...) as one word. A FAIL line gives file:line and the start of the sentence.
Exit 1 on any FAIL. WARN lines do not change the exit code.

Why these rules (the report is read by a professor, who sees the same filler words in every machine-written text):
  S1  Banned words and phrases. They add tone, not content: a sentence that holds one says less than it seems to.
      "robust" is allowed only as the model name in code font (D49): \\kind{robust} (the report's model-name
      macro) or \\texttt{robust}. As an ordinary word, also in \\emph{}, captions, headings, tables and figures, it
      fails. The model name still counts in the overuse report (S5).
  S2a An em dash in prose. Use a comma, a colon, a full stop or brackets. ("--" for a range is fine.)
  S2b "if ..., then" in one sentence. The "then" repeats what "if" says; write "if ..., X".
  S2c A sentence that starts with "This" or "These" and a verb. The reader must guess what "this" is; name it.
  S2d (WARN) "X, Y, and Z" with three abstract qualities. A list of three vague nouns hides a missing claim.
  S2e A sentence that starts with "Here," or "Here we". It is filler before the real sentence.
  S3  Sentence length: FAIL above 25 words, WARN above 20. A long sentence hides which part is the claim. A math
      group counts as one word.
  S4  (WARN) Hedges "may", "might", "could", "would", "should". The report states results; a real limit is
      written as "cannot be claimed" or with its condition ("only where all three seeds agree").
  S6  (WARN) Rare formal words that people seldom choose in technical writing (aforementioned, henceforth,
      plethora, facilitate, ...). A plain word says the same and a reader does not stop at it.
  S7  A stock connector at the start of a sentence ("As such", "That said", "Indeed", "Thus", "Moreover", ...).
      It links nothing the content does not link already. FAIL, no threshold (user decision).
  S8  (WARN) Two sentences in a row start with the same word. The rhythm shows a template; merge or reorder.
  S5  Overuse report. INFO lines list the 20 most frequent prose words that are not stopwords and not technical
      terms (per 1000 words); WARN for a non-technical word above 4 per 1000. A word that returns in every sentence
      is a tic of the text, not a term.
Quotes in ``...'' are exempt from S1, S2 and S6 (a quote keeps the words of its source). A sentence that must break
a rule for another reason goes into checks/style_allowlist.txt with its reason (exact sentence, all rules off).
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "checks"))

import check_numbers as cn  # noqa: E402  (its reduction of LaTeX to plain text is reused, not copied)

MODEL_MACROS = ("kind", "texttt")  # the report writes model names as \kind{robust}; \texttt for code names
DROP_CMDS = set(cn.CITES) | {"ref", "eqref", "autoref", "cref", "Cref", "pageref", "label"}
NOT_NUMBER_MACROS = {"ResultTODO", "FigTODO", "LitTODO", "CiteTODO", "TeX", "LaTeX", "InputIfFileExists",
                     "RequirePackage", "IEEEauthorblockN", "IEEEauthorblockA", "IEEEPARstart"}
MARK = "\ue001"  # inside the model name robust: S1 does not see the word, S5 counts it
DASH = "\ue000"  # marks an em dash through the reduction (plain_tex would turn it into an en dash)
MAX_FAIL, MAX_WARN = 25, 20

# ---- S1: banned words (whole words, case-insensitive, with inflections)
BANNED = [
    r"delv(?:e|es|ed|ing)", r"leverag(?:e|es|ed|ing)", r"utili[sz](?:e|es|ed|ing|ation)", r"seamless(?:ly)?",
    r"crucial(?:ly)?", r"pivotal(?:ly)?", r"paramount", r"intricate(?:ly)?|intricacy|intricacies",
    r"comprehensive(?:ly)?", r"robust(?:ly|ness)?", r"powerful(?:ly)?", r"notably", r"furthermore", r"moreover",
    r"additionally", r"(?<!the )(?<!an )(?<!a )underscor(?:es?|ed|ing)", r"showcas(?:e|es|ed|ing)", r"landscapes?", r"realms?",
    r"tapestry", r"harness(?:es|ed|ing)?", r"unlock(?:s|ed|ing)?", r"navigat(?:e|es|ed|ing)",
    r"foster(?:s|ed|ing)?", r"holistic(?:ally)?", r"nuanced", r"elevat(?:e|es|ed|ing)", r"streamlin(?:e|es|ed|ing)",
    r"cutting[- ]edge", r"game[- ]changers?", r"groundbreaking", r"remarkabl[ey]", r"meticulous(?:ly)?",
    r"embark(?:s|ed|ing)?", r"journeys?", r"testament", r"vital(?:ly)?", r"boast(?:s|ed|ing)?", r"simply",
    r"in order to", r"it is worth noting", r"it is important to note", r"plays? a (?:crucial|key|vital) role",
    r"in conclusion", r"in summary", r"to summari[sz]e", r"overall,", r"not only\b.*\bbut also",
    r"not just", r"rather than merely", r"a wide range of", r"in the realm of", r"serv(?:e|es|ed|ing) as",
    r"stand(?:s|ing)? as", r"stood as", r"when it comes to", r"at its core", r"sh(?:e|ed)ds? light",
    r"essential(?:ly)?",
    # "key" as an adjective: followed by a word that is not a preposition, verb or article ("the key to", "key is")
    r"keys?(?=\s+(?!(?:of|to|is|are|was|were|in|for|from|and|or|that|which|with|on|at|by|as|the|a|an|can|has|"
    r"have|does|do|will)\b)[a-z])",
]
BANNED_RE = [(p, re.compile(r"(?<![A-Za-z])(?:" + p + r")(?![A-Za-z])", re.I | re.S)) for p in BANNED]

# ---- S2
IF_THEN = re.compile(r"\bif\b.*\bthen\b", re.I)
THIS_VERBS = (
    "is are was were has have had shows show showed means mean gives give gave suggests suggest indicates indicate "
    "implies imply makes make allows allow leads lead explains explain confirms confirm demonstrates demonstrate "
    "reveals reveal holds hold does do can cannot could may might will would should must seems seem provides "
    "provide works work helps help ensures ensure requires require produces produce causes cause tells tell "
    "reflects reflect follows follow also thus then only still not never always often mostly further")
THIS_RE = re.compile(r"^(?:This|These)\s+(?:" + "|".join(THIS_VERBS.split()) + r")\b")
HERE_RE = re.compile(r"^Here(?:,|\s+we\b)")
ABSTRACT = set("""accuracy efficiency robustness reliability flexibility scalability simplicity complexity performance
quality effectiveness adaptability generality stability speed fairness interpretability practicality versatility
resilience security privacy usability transparency consistency clarity precision sustainability applicability
generalizability generalisability modularity elegance power value significance importance relevance novelty
efficient flexible robust reliable scalable simple complex effective adaptive general stable fast accurate
versatile resilient secure transparent consistent clear precise practical novel relevant significant important
elegant powerful""".split())
TRIPLE_RE = re.compile(r"\b([A-Za-z-]+),\s+([A-Za-z-]+),?\s+(?:and|or)\s+([A-Za-z-]+)\b")

# ---- S6: rare formal words (WARN)
RARE = [r"aforementioned", r"henceforth", r"thereby", r"wherein", r"whereby", r"heretofore", r"plethora", r"myriad",
        r"salient", r"commenc(?:e|es|ed|ing)", r"endeavou?r(?:s|ed|ing)?", r"facilitat(?:e|es|ed|ing)",
        r"ascertain(?:s|ed|ing)?", r"elucidat(?:e|es|ed|ing)", r"multifaceted", r"juxtapos(?:e|es|ed|ing)",
        r"paradigms?", r"synerg(?:y|ies|istic)", r"herein", r"hereby", r"thereof", r"whilst", r"amongst"]
RARE_RE = re.compile(r"(?<![A-Za-z])(?:" + "|".join(RARE) + r")(?![A-Za-z])", re.I)

# ---- S7, S8
CONNECTORS = re.compile(r"^(?:As such|That said|In turn|To this end|With this in mind|Importantly|Interestingly|"
                        r"Crucially|Notably|Ultimately|Essentially|Indeed|Accordingly|Consequently|Hence|Thus|"
                        r"Furthermore|Moreover|Additionally|Therefore)\b[ ,]")


def first_word(sent):
    m = re.match(r"[^A-Za-z0-9]*([A-Za-z0-9]+)", sent)
    return m.group(1).lower() if m else ""


# ---- S4
HEDGE_RE = re.compile(r"(?<![A-Za-z])(may|might|could|would|should)(?![A-Za-z])", re.I)


class Hit:
    def __init__(self, level, rule, file, line, sentence, msg):
        self.level, self.rule, self.file, self.line, self.sentence, self.msg = level, rule, file, line, sentence, msg

    def __str__(self):
        start = self.sentence[:70] + ("..." if len(self.sentence) > 70 else "")
        return f'{self.level} {self.file}:{self.line}: {self.rule} {self.msg}: "{start}"'


# ---------------------------------------------------------------- reduce TeX to sentences

def _same(raw, a, b, ch=" "):
    """raw with raw[a:b] replaced by ch (newlines kept when ch is a space), same length."""
    seg = raw[a:b]
    return raw[:a] + (re.sub(r"[^\n]", " ", seg) if ch == " " else ch * len(seg)) + raw[b:]


def _sub_keep_length(raw, pattern, fn, flags=0):
    out, last = [], 0
    for m in re.finditer(pattern, raw, flags):
        r = fn(m)
        assert len(r) == len(m.group()), (pattern, m.group())
        out.append(raw[last:m.start()] + r)
        last = m.end()
    return "".join(out) + raw[last:]


BLOCK_RE = (r"\\begin\s*\{(tabular\*?|tabularx|longtable|array|tikzpicture|verbatim|lstlisting)\}"
            r".*?\\end\s*\{\1\}")


def block_hits(raw, name):
    """S1 hits for "robust" in tables and TikZ figures, which are not reduced to sentences."""
    raw = cn.strip_tex_comments(raw)
    hits = []
    for m in re.finditer(BLOCK_RE, raw, re.S):
        body = re.sub(r"\\(?:kind|texttt)\s*\{\s*robust\s*\}", lambda k: " " * len(k.group()), m.group())
        for w in re.finditer(r"(?<![A-Za-z])robust(?:ly|ness)?(?![A-Za-z])", body, re.I):
            line = cn.line_of(raw, m.start() + w.start())
            hits.append(Hit("FAIL", "S1", name, line, raw.splitlines()[line - 1].strip(), "banned 'robust' in a "
                            "table or figure"))
    return hits


def reduce_raw(raw):
    """Same-length TeX in which math, model names and number macros are one-word runs and what is not prose is
    blanked. Positions stay those of the file."""
    raw = cn.strip_tex_comments(raw)
    # preamble and bibliography
    m = re.search(r"\\begin\s*\{document\}", raw)
    if m:
        raw = _same(raw, 0, m.end())
    m = re.search(r"\\bibliographystyle|\\bibliography\b|\\begin\s*\{thebibliography\}|\\end\s*\{document\}", raw)
    if m:
        raw = _same(raw, m.start(), len(raw))
    # cites and refs go with their notes (\cite[Table~II]{key})
    for m in list(re.finditer(r"\\([A-Za-z]+)\*?", raw)):
        if m.group(1) in DROP_CMDS:
            spans = cn.args_after(raw, m.end(), 1, 1)
            end = spans[-1][1] if spans else m.end()
            raw = _same(raw, m.start(), end)
    # definitions are not prose
    for m in list(re.finditer(r"\\(?:re)?newcommand\*?|\\newcolumntype|\\def\b|\\(?:re)?newenvironment", raw)):
        spans = cn.args_after(raw, m.end(), 2, 3)
        end = spans[-1][1] if spans else m.end()
        raw = _same(raw, m.start(), end)
    # tables, TikZ and verbatim bodies are not prose; "robust" in them (cells, node text) is still reported
    raw = _sub_keep_length(raw, BLOCK_RE, lambda m: re.sub(r"[^\n]", " ", m.group()), re.S)
    # math: one word. A display ends its sentence.
    math = (r"(?P<disp>\\begin\s*\{(?P<env>equation|align|gather|multline|eqnarray|displaymath)\*?\}.*?"
            r"\\end\s*\{(?P=env)\*?\}|\\\[.*?\\\]|\$\$.*?\$\$)"
            r"|(?P<inl>\\\(.*?\\\)|(?<!\\)\$.*?(?<!\\)\$)")
    raw = _sub_keep_length(raw, math, lambda m: "M" * (len(m.group()) - 1) + ("." if m.group("disp") else "M"), re.S)

    # model names and code (\kind{adj}, \texttt{a.py}): one word, so a dot in a file name ends no sentence.
    # \kind{robust} and \texttt{robust} become a word that S1 does not match but S5 counts as "robust" (DASH2 inside).
    out, last = [], 0
    for m in re.finditer(r"\\(" + "|".join(MODEL_MACROS) + r")\s*(?=\{)", raw):
        spans = cn.args_after(raw, m.end(), 0, 1)
        if m.start() < last or not spans:
            continue
        end = spans[0][1]
        n = end - m.start()
        name = raw[spans[0][0] + 1:end - 1].strip().lower()
        out.append(raw[last:m.start()] + (("rob" + MARK + "ust" + MARK * (n - 7)) if name == "robust" and n >= 7
                                          else "K" * n))
        last = end
    raw = "".join(out) + raw[last:]
    # number macros (\GainAdjConst..., \Design...): one word
    raw = _sub_keep_length(raw, r"\\([A-Z][A-Za-z]*)", lambda m: m.group() if m.group(1) in NOT_NUMBER_MACROS
                           else "N" * len(m.group()))
    # em dashes
    raw = raw.replace("\u2014", DASH)
    raw = re.sub(r"(?<!-)---(?!-)", DASH * 3, raw)
    # options after \begin{env}, and other layout
    raw = _sub_keep_length(raw, r"(\\begin\{[A-Za-z*]+\})(\s*\[[^\]]*\])",
                           lambda m: m.group(1) + re.sub(r"[^\n]", " ", m.group(2)))
    return cn.blank_layout(raw)


SPLIT = re.compile(r"[.!?]+['\")\]]*(?=\s|$)")


def sentences(raw, text=None):
    """List of (start position in raw, plain sentence) for the reduced TeX."""
    t = cn.plain_tex(raw)
    t.raw = raw
    s, breaks = t.s, set(cn.layout_breaks(t))
    cuts = set(breaks)
    for m in SPLIT.finditer(s):
        word = re.search(r"([A-Za-z.]+)$", s[max(0, m.start() - 6):m.start()])
        if word and word.group(1).lower().strip(".") in cn.ABBREVIATIONS:
            continue
        cuts.add(m.end())
    cuts = sorted(c for c in cuts if 0 < c < len(s)) + [len(s)]
    out, a = [], 0
    for b in cuts:
        seg = s[a:b]
        lead = len(seg) - len(seg.lstrip())
        seg = re.sub(r"\s+", " ", seg).strip()
        if re.search(r"[A-Za-z0-9\ue000]", seg):
            out.append((t.pos[a + lead] if a + lead < len(t.pos) else 0, seg))
        a = b
    return out


def word_count(sentence):
    return sum(1 for w in sentence.split() if re.search(r"[A-Za-z0-9]", w))


def read_allowlist(path):
    """{sentence: reason}; a line is 'sentence || reason'; # starts a comment line."""
    entries = {}
    path = Path(path)
    if not path.is_file():
        return entries
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if " || " not in line or not line.split(" || ", 1)[1].strip():
            raise SystemExit(f"{path}:{n}: a line is 'sentence || reason', and the reason may not be empty")
        sent, reason = line.split(" || ", 1)
        entries[re.sub(r"\s+", " ", sent).strip()] = reason.strip()
    return entries


def check_sentence(sent, file, line):
    hits = []

    def add(level, rule, msg):
        hits.append(Hit(level, rule, file, line, sent, msg))
    plain = re.sub(r"``.*?''", lambda m: " " * len(m.group()), sent)  # quotes keep their source's words (S1, S2)
    for pattern, rx in BANNED_RE:
        m = rx.search(plain)
        if m:
            add("FAIL", "S1", f"banned '{m.group().strip()}'")
    if DASH in plain:
        add("FAIL", "S2a", "em dash")
    if IF_THEN.search(plain):
        add("FAIL", "S2b", "'then' after 'if'")
    m = THIS_RE.match(plain)
    if m:
        add("FAIL", "S2c", f"vague '{m.group().split()[0]}' before a verb")
    if HERE_RE.match(plain):
        add("FAIL", "S2e", "starts with 'Here'")
    for m in TRIPLE_RE.finditer(plain):
        if all(g.lower() in ABSTRACT for g in m.groups()):
            add("WARN", "S2d", f"three abstract words '{m.group()}'")
    m = CONNECTORS.match(sent)
    if m:
        add("FAIL", "S7", f"stock connector '{m.group().strip(' ,')}' at the start of a sentence")
    m = RARE_RE.search(plain)
    if m:
        add("WARN", "S6", f"rare formal word '{m.group()}'; use the plain word")
    n = word_count(sent)
    if n > MAX_FAIL:
        add("FAIL", "S3", f"{n} words (limit {MAX_FAIL})")
    elif n > MAX_WARN:
        add("WARN", "S3", f"{n} words (WARN above {MAX_WARN})")
    words = sorted({m.group(1).lower() for m in HEDGE_RE.finditer(sent)})
    if words:
        add("WARN", "S4", "hedge " + ", ".join(words))
    return hits


def check_tex(raw, name, allow=None, used=None, collect=None, items=None):
    """Hits for one TeX source (a string); name is the file name that the hits print. collect: a list that
    receives every sentence (for the overuse report)."""
    allow = allow or {}
    hits = block_hits(raw, name)
    prev = ""
    for pos, sent in sentences(reduce_raw(raw)):
        line = cn.line_of(raw, pos)
        if collect is not None:
            collect.append(sent)
        if items is not None:
            items.append((name, line, sent))
        if sent in allow:
            if used is not None:
                used.add(sent)
            prev = ""
            continue
        hits += check_sentence(sent, name, line)
        word = first_word(sent)
        if word and word == prev and word not in ("the", "a", "an"):  # articles repeat in normal prose
            hits.append(Hit("WARN", "S8", name, line, sent, f"two sentences in a row start with '{word}'"))
        prev = word
    return hits


STOPWORDS = set("""a about above after again against all also although always am an and any are as at be because been
before being below between both but by can cannot could did do does doing down during each either else even every
few for from further had has have having he her here hers him his how i if in into is it its itself just least less
let many may me might more most much must my no nor not of off on once one only or other our ours out over own per
same several shall she should since so some such than that the their theirs them then there these they this those
through thus to too two three four five six under until up upon us use used uses using very via was we were what when
where whether which while who whom whose why will with within without would yet you your first second third
both another others whereas where however therefore hence thereby onto among across along around beyond toward
towards already still ever never often mostly nearly almost enough rather quite like then now new e.g i.e et al
vs fig sec table eq""".split())
TECHNICAL = set("""snr snrs psnr ssim pilot pilots seed seeds model models channel channels encoder decoder encoders
decoders gain loss losses db awgn rayleigh fading jscc deepjscc adjscc adj af rate rates test tests training train
trained trains input inputs sign image images network networks error errors estimate estimates estimated estimator
estimation offset offsets side sides block blocks symbol symbols noise noisy power energy value values point points
pass passes passed rule rules claim claimed claims difference differences mean means result results report kodak
cifar-10 cifar jpeg2000 digital link links code codes capacity cliff effect true average instantaneous energy
modules module attention feature features baseline baselines decoder's encoder's k/n n= sec fading draws draw
run runs data set sets range ranges low high higher lower largest small large positive negative isolated""".split())
OVERUSE_PER_1000 = 4.0


def prose_words(sentences_):
    """Lowercase prose words of the sentences; the runs that stand for math, names and numbers are dropped."""
    words, total = [], 0
    for sent in sentences_:
        for tok in sent.split():
            if re.fullmatch(r"[MNK]{2,}\W*", tok):
                total += 1
                continue
            if not re.search(r"[A-Za-z0-9]", tok):
                continue
            total += 1
            w = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", tok.replace(MARK, "")).lower()
            if len(w) >= 3 and w.isalpha():
                words.append(w)
    return words, total


def overuse(sentences_, top=20):
    """S5: INFO lines for the most frequent non-technical words; WARN above OVERUSE_PER_1000 per 1000 words."""
    words, total = prose_words(sentences_)
    if not total:
        return []
    counts = {}
    for w in words:
        if w not in STOPWORDS and w not in TECHNICAL:
            counts[w] = counts.get(w, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    hits = []
    for w, n in ranked[:top]:
        hits.append(Hit("INFO", "S5", "report", 0, w, f"'{w}' {n}x, {1000 * n / total:.1f} per 1000 words"))
    for w, n in ranked:
        if 1000 * n / total > OVERUSE_PER_1000:
            hits.append(Hit("WARN", "S5", "report", 0, w, f"overused '{w}': {n}x, {1000 * n / total:.1f} per 1000 "
                            f"words (limit {OVERUSE_PER_1000:g}): cut or merge the repeated sentence, or keep "
                            f"the plain word; do not swap in a rarer synonym"))
    return hits


def source_files(root, tex=None):
    """report.tex and the files it inputs, except the generated ones; (path, name) pairs."""
    top = Path(tex) if tex else Path(root) / "report" / "report.tex"
    seen, todo = [], [top]
    while todo:
        f = todo.pop(0)
        if f in seen or not f.is_file():
            continue
        seen.append(f)
        raw = cn.strip_tex_comments(f.read_text())
        for m in re.finditer(r"\\(?:input|include)\s*\{([^{}]+)\}", raw):
            target = f.parent / m.group(1)
            if target.suffix != ".tex":
                target = target.with_name(target.name + ".tex")
            if target.name not in cn.GENERATED_TEX:
                todo.append(target)
    return seen


def check(root=ROOT, allowlist=None, tex=None):
    root = Path(root)
    allow = read_allowlist(allowlist or root / "checks" / "style_allowlist.txt")
    used, hits, sents, items = set(), [], [], []
    for f in source_files(root, tex):
        try:
            name = str(f.relative_to(root))
        except ValueError:
            name = str(f)
        hits += check_tex(f.read_text(), name, allow, used, sents, items)
    hits += overuse(sents)
    for sent in sorted(set(allow) - used):
        hits.append(Hit("WARN", "S0", "checks/style_allowlist.txt", 0, sent, "allowlist entry matches no sentence"))
    return hits


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--allowlist", default=None)
    p.add_argument("--tex", default=None, help="the main TeX file (default <root>/report/report.tex)")
    a = p.parse_args(argv)
    hits = check(a.root, a.allowlist, a.tex)
    for h in hits:
        print(h if h.level != "INFO" else f"INFO {h.msg}")
    fails = [h for h in hits if h.level == "FAIL"]
    warns = [h for h in hits if h.level == "WARN"]
    by = {}
    for h in hits:
        by.setdefault((h.level, h.rule), 0)
        by[(h.level, h.rule)] += 1
    print(f"{len(fails)} FAIL, {len(warns)} WARN" + "".join(f"; {lv} {r}: {n}" for (lv, r), n in sorted(by.items())))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
