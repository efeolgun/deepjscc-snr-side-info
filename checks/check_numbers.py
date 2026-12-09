"""Every result number in the report, poster and slides comes from a generated file.

  python checks/check_numbers.py [--root .] [--allowlist checks/literal_allowlist.txt]
  python checks/check_numbers.py --root smoke/claims --results smoke/results --claims smoke/claims/claims.json --smoke

Sources: every file under report/, poster/ and slides/, whatever its suffix (TeX reads any file through \\input):
TeX and TeX-like files (.tex .sty .cls ... and any unknown suffix), HTML, SVG, JavaScript, CSS and Markdown;
of a .bst only its quoted strings that hold text (not its comments, not a string that is only a number, date or
version: style program constants). Not read: images and fonts, and .bib (checks/check_citations.py). Not scanned
as sources, but regenerated and compared byte for byte: report/numbers.tex, report/litnumbers.tex,
report/design.tex (design numbers from the code, scripts/design_numbers.py) and every file in any generated/
folder. A build/ folder inside report/, poster/ or slides/ fails.

A result number is any of these, after LaTeX and HTML markup is reduced to plain text (a control word becomes a
space, so digits glued to it stay visible):
  - a number with a unit: dB, dBs, decibel(s), %, percent, per cent, percentage point(s), ×, x, times, fold,
    thousand, million, in any spelling of the gap, also number words ("two dB", "four thousand");
  - every number of a range or list that ends in such a unit ("from 0.41 to 1.37 dB", "0.41--1.37 dB");
  - every number inside \\SI, \\qty, \\num, \\SIrange, \\numrange, \\SIlist, \\numlist (also 1.37e0);
  - any other number, decimal or whole, in prose, math, tables, captions, \\cite notes and \\url text;
  - in HTML, also the alt, title, aria-label, placeholder, value, label and content attributes and the quoted
    strings in <script> and <style>.
Each one fails unless an allowlist line covers it (checks/literal_allowlist.txt: the literal and a context
phrase; a number inside a listed phrase is part of it), or it is a position in the document: "Sec. 4.2",
"Fig. 3", "Table III", "Eq. (2)", "pp. 1555 to 1559", "line 45", a year of a citation ("Xu et al. (2022)",
"2019~\\cite{x}"), a grid SNR in "at an SNR of 10 dB" or a V2 offset in "with an offset of 2 dB", and then not
next to a comparison word ("at an SNR of 3 dB lower" fails). Not counted: a number glued to a name by a hyphen
(CIFAR-10), a length (3pt), a macro parameter (#1).

Also fails: a user \\newcommand, \\def, \\let, \\setcounter or similar whose body holds a number; LaTeX that
computes, reads or hides numbers (\\csname, \\csuse, \\UseName, \\ifcsname, \\expandafter, \\char, \\verb,
verbatim environments, \\numexpr, \\pgfmathparse, \\addplot, ...), the names claimfail@ and claimdraws@; a
number in a TikZ option (label= prints); \\input, \\include, \\InputIfFileExists (and the other forms) of a
file outside report/, poster/ and slides/, of a .bbl, or of a file that does not exist (a staged deletion);
\\usepackage of a local file outside them; an image (\\includegraphics, HTML src, Markdown ![](), CSS url())
that is not a file under figures/ with a figures/MANIFEST.tsv row of the same sha256; any reference to smoke/ and
the word SMOKE in a main source; in poster and slides, a script that loads data (fetch, XMLHttpRequest, import,
attr() in CSS, a remote script) or computes a number in code; a redefinition of the claim framework macros; a
claim macro that is not in numbers.tex, is missing, or fails the claim rule and is used without
\\FailedClaim{}; \\FailedClaim{} of a claim that does not fail the rule; a claim that changes with the fading
draws (D41) used without \\DrawSensitiveClaim{}, or \\DrawSensitiveClaim{} of another claim; an HTML element
with data-claim="<Id>" (or data-lit) whose text differs from generated/numbers.json. numbers.tex must equal what
scripts/claims.py writes from claims.json, and claims.json what it computes from the result CSV files. A \\Design
macro must be defined in report/design.tex, never by hand. Exit code 1 on any failure.

check_pdf_text() is the catch-all of a final build (scripts/build_report.py): every number in the PDF text must
be a value of a generated file or the allowlist, or a document position.
"""
import argparse
import bisect
import hashlib
import html
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jscc.experiments import OFFSETS, SUITE_SNRS  # noqa: E402

WEB, SCRIPT = (".html", ".htm", ".svg", ".xhtml"), (".js", ".mjs", ".css")
GENERATED_TEX = ("numbers.tex", "litnumbers.tex", "design.tex")
GENERATED_STEMS = tuple(name[:-4] for name in GENERATED_TEX)
FOLDERS = ("report", "poster", "slides")


def load_claims_module(root=ROOT):
    spec = importlib.util.spec_from_file_location("claims_for_check", Path(root) / "scripts" / "claims.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def design_tex(root=ROOT):
    """report/design.tex as scripts/design_numbers.py writes it from the code (imports torch: called only when
    report/design.tex exists or a \\Design macro is used)."""
    spec = importlib.util.spec_from_file_location("design_for_check", Path(root) / "scripts" / "design_numbers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.design_tex()


# ---------------------------------------------------------------- reduce markup to plain text, keep positions

class Text:
    """A string with, for each character, its position in the original file."""

    def __init__(self, s, pos=None):
        self.s, self.pos = s, list(range(len(s))) if pos is None else pos

    def sub(self, pattern, repl, flags=0):
        out, pos, last = [], [], 0
        for m in re.finditer(pattern, self.s, flags):
            out.append(self.s[last:m.start()])
            pos += self.pos[last:m.start()]
            r = repl(m) if callable(repl) else m.expand(repl)
            out.append(r)
            at = self.pos[m.start()] if m.start() < len(self.pos) else (self.pos[-1] if self.pos else 0)
            pos += [at] * len(r)
            last = m.end()
        out.append(self.s[last:])
        pos += self.pos[last:]
        return Text("".join(out), pos)


def blank(m):
    return re.sub(r"[^\n]", " ", m.group())


def balanced(text, i):
    """End index (exclusive) of the brace group that starts at text[i] == '{', or None."""
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "\\":
            continue
        if text[j] == "{" and (j == 0 or text[j - 1] != "\\"):
            depth += 1
        elif text[j] == "}" and text[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return j + 1
    return None


def args_after(text, i, n_opt=2, n_req=1):
    """Spans of the optional [..] and required {..} arguments that follow position i."""
    spans, j = [], i
    for _ in range(n_opt + n_req + 2):
        k = j
        while k < len(text) and text[k] in " \t\n*":
            k += 1
        if k < len(text) and text[k] == "[" and n_opt:
            e = text.find("]", k)
            if e < 0:
                break
            spans.append((k, e + 1))
            n_opt -= 1
            j = e + 1
        elif k < len(text) and text[k] == "{" and n_req:
            e = balanced(text, k)
            if e is None:
                break
            spans.append((k, e))
            n_req -= 1
            j = e
        elif k < len(text) and text[k] == "(" and n_opt and text.find(")", k) > 0:  # \cmidrule(lr){2-3}
            e = text.find(")", k)
            spans.append((k, e + 1))
            n_opt -= 1
            j = e + 1
        else:
            break
    return spans


# Commands whose arguments are layout, file names or labels, not text. (name, required arguments to blank)
LAYOUT = {"vspace": 1, "hspace": 1, "setlength": 2, "addtolength": 2, "resizebox": 2, "scalebox": 1, "rule": 2,
          "raisebox": 1, "linespread": 1, "fontsize": 2, "includegraphics": 1, "input": 1, "include": 1,
          "label": 1, "ref": 1, "eqref": 1, "autoref": 1, "cref": 1, "Cref": 1, "pageref": 1, "href": 1,
          "usepackage": 1, "documentclass": 1, "bibliography": 1, "bibliographystyle": 1, "addbibresource": 1,
          "graphicspath": 1, "multicolumn": 2, "multirow": 2, "cline": 1, "cmidrule": 1, "color": 1,
          "textcolor": 1, "colorbox": 1, "fcolorbox": 2, "definecolor": 3, "parbox": 1, "begin": 1, "end": 1, "setcounter": 0,
          "columnbreak": 0, "newpage": 0, "IEEEoverridecommandlockouts": 0, "arraystretch": 0, "tabcolsep": 0,
          "hyphenation": 1, "pagestyle": 1, "thispagestyle": 1, "newlength": 1, "captionsetup": 1}
# Citation commands: the key is blanked, the optional note ("[Sec. 4.4]", "[a gain of 1.4 dB]") prints and is scanned.
CITES = ("cite", "citep", "citet", "nocite", "citeauthor", "citeyear", "citealp", "citealt", "Cite", "parencite",
         "textcite", "autocite")
TABULAR = re.compile(r"\\begin\{(tabular\*?|tabularx|longtable|array|tabu)\}")
LENGTH = r"(?:pt|cm|mm|em|ex|bp|pc|sp|mu|in|px|rem|vh|vw)\b|\\(?:linewidth|textwidth|columnwidth|hsize|textheight|paperwidth|" \
         r"paperheight|baselineskip|unitlength|width|height|fill|stretch|[A-Za-z]*(?:sep|rule|width|height|skip|indent))\b"


def blank_layout(raw):
    """Blank the arguments of layout commands, tabular column specs and TikZ coordinates and options."""
    text = list(raw)
    for m in re.finditer(r"\\([A-Za-z]+)\*?", raw):
        name = m.group(1)
        if name in LAYOUT or name in CITES or name == "url":
            spans = args_after(raw, m.end(), 2, LAYOUT.get(name, 1))
            if name in CITES:  # the key only
                spans = [(a, b) for a, b in spans if raw[a] == "{"]
            elif name == "url":  # a web address is not a value; any other text in \url prints and is scanned
                spans = [(a, b) for a, b in spans if re.match(r"\{\s*(?:[a-z]+://|www\.|mailto:)", raw[a:b])]
            for a, b in spans:
                for k in range(a, b):
                    if text[k] != "\n":
                        text[k] = " "
    for m in TABULAR.finditer(raw):  # column spec after \begin{tabular}[pos]{spec} (tabularx: {width}{spec})
        for a, b in args_after(raw, m.end(), 1, 2 if "x" in m.group(1) or "*" in m.group(1) else 1):
            for k in range(a, b):
                if text[k] != "\n":
                    text[k] = " "
    out = "".join(text)
    out = re.sub(r"\b[A-Za-z]+!\d+(?:![A-Za-z]+(?:!\d+)?)*", blank, out)  # xcolor mixes such as red!6
    out = re.sub(r"#+\d", blank, out)  # macro parameters
    out = re.sub(r"(" + DEFINER_NAME + r")(\s*\[\d\])", lambda m: m.group(1) + blank_str(m.group(2)), out)  # [n]
    out = re.sub(r"(?:" + DEFINERS + r")\s*\{?\\(?:" + "|".join(LAYOUT_PARAMS) + r")\}?\s*\{[^{}]*\}", blank, out)
    for m in re.finditer(r"\\begin\s*\{tikzpicture\}.*?\\end\s*\{tikzpicture\}", raw, re.S):
        seg = re.sub(r"\([^()]*\)|\[[^\]]*\]", blank, out[m.start():m.end()])
        out = out[:m.start()] + seg + out[m.end():]
    return out


def strip_tex_comments(raw):
    return re.sub(r"(?<!\\)%.*", blank, raw)


SIUNITX = re.compile(r"\\(SI|qty|num|SIrange|qtyrange|numrange|SIlist|qtylist|numlist|ang)\b")
UNIT_MACROS = [(r"\\decibel\b|\\deci\s*\\bel\b|\\dB\b", "dB"), (r"\\(?:text)?percent\b|\\%", "%"),
               (r"\\times\b|\\texttimes\b|\u00d7", "\u00d7"), (r"\\pm\b|\\textpm\b", "\u00b1")]
WRAPPERS = r"\\(?:mathrm|text|textrm|textnormal|mbox|si|unit|mathit|textit|textbf|mathbf|emph|ensuremath|" \
           r"textsf|texttt|mathsf|operatorname|hbox|underline|textsc|textup|mathup|boldsymbol|bm)\s*\{"
SPACES = r"\\[,;:! ]|\\(?:thinspace|enspace|enskip|quad|qquad|nobreakspace|xspace|space|nolinebreak)\b|~|" \
         r"[\u00a0\u2009\u202f\u2002\u2003\u2006\u2007\u2008\u200a]"


SYMBOLS = [(r"\\(?:var)?epsilon\b", "\u03b5"), (r"\\sigma\b", "\u03c3"), (r"\\in\b", "\u2208"),
           (r"\\(?:l|c)?dots\b", "\u2026"), (r"\\le(?:q)?\b", "\u2264"), (r"\\ge(?:q)?\b", "\u2265")]


def siunitx_spans(raw):
    out = []
    for m in SIUNITX.finditer(raw):
        spans = args_after(raw, m.end(), 2, 3)
        if spans:
            out.append((m.start(), spans[-1][1]))
    return out


def expand_siunitx(t):
    def one(m):
        raw = m.group()
        name = m.group(1)
        args = [raw[a + 1:b - 1] for a, b in args_after(raw, len(m.group(0).split("{")[0]), 2, 3)
                if raw[a] == "{"]
        if not args:
            return raw
        if name in ("SIrange", "qtyrange", "numrange"):
            return f"{args[0]} to {args[1]} {args[2] if len(args) > 2 else ''} "
        if name in ("SIlist", "qtylist", "numlist"):
            return ", ".join(args[0].split(";")) + (f" {args[1]}" if len(args) > 1 else "") + " "
        return " ".join(args[:2]) + " "
    pattern = r"\\(SI|qty|num|SIrange|qtyrange|numrange|SIlist|qtylist|numlist|ang)\b\s*(?:\[[^\]]*\]\s*)?" \
              r"(?:\{[^{}]*\}\s*(?:\[[^\]]*\]\s*)?){1,3}"
    return t.sub(pattern, one)


def plain_tex(raw):
    """Plain text of comment-stripped, layout-blanked TeX, with positions into raw. The closing brace of a heading
    or caption title becomes a space, so the title does not glue to the next word."""
    ends = heading_ends(raw)
    if ends:
        chars = list(raw)
        for e in ends:
            chars[e - 1] = "\x00"  # a file that holds \x00 fails the check before it is read as TeX
        raw = "".join(chars)
    t = Text(raw)
    t = t.sub(r"\$-\$|\$\{-\}\$|\\ensuremath\{-\}|\\textminus\b|\\text\{-\}|\u2212", "-")
    t = expand_siunitx(t)
    for pattern, repl in UNIT_MACROS:
        t = t.sub(pattern, repl)
    t = t.sub(WRAPPERS, "")
    t = t.sub(r"(\\[A-Za-z@]+\*?)\{", r"\1 {")  # a control word stays apart from its argument (\\LitTODO{xu2022...)
    t = t.sub(r"\{,\}", ",")
    t = t.sub(r"(?<!\\)\}\s*\{", " ")  # two arguments in a row stay apart (\\frac{137}{100})
    t = t.sub(r"(?<!\\)[{}]", "")
    t = t.sub("\x00", " ")
    t = t.sub(r"\\([{}])", r"\1")
    t = t.sub(SPACES, " ")
    for pattern, repl in SYMBOLS:
        t = t.sub(pattern, repl)
    t = t.sub(r"\\[A-Za-z@]+\*?", " ")  # any other control word: its digits stay apart ("\\quad2", "\\frac{1}{2}")
    t = t.sub(r"\$|\\\(|\\\)|\\\[|\\\]", "")
    t = t.sub(r"---|--|\u2013|\u2014", " \u2013 ")
    t = t.sub(r"\s+", " ")
    return t


HTML_ATTRS = ("alt", "title", "aria-label", "placeholder", "value", "label", "content")


def web_text(raw, suffix):
    """Visible text of HTML or SVG (tags blanked, scanned attribute values and script/style strings kept)."""
    if suffix in SCRIPT:
        return strings_only(raw)
    text = re.sub(r"<!--.*?-->", blank, raw, flags=re.S)

    text = re.sub(r"(<(?:style|script)\b[^>]*>)(.*?)(</(?:style|script)\s*>)",
                  lambda m: blank_str(m.group(1)) + strings_only(m.group(2)) + blank_str(m.group(3)),
                  text, flags=re.S | re.I)

    def tag(m):
        out = list(blank_str(m.group()))
        for a in re.finditer(r"([\w:-]+)\s*=\s*(\"[^\"]*\"|'[^']*')", m.group()):
            if a.group(1).lower() in HTML_ATTRS:
                for k in range(a.start(2) + 1, a.end(2) - 1):
                    out[k] = m.group()[k]
        return "".join(out)
    return re.sub(r"<[^>]*>", tag, text)


def strip_html_comments(raw):
    return re.sub(r"<!--.*?-->", blank, raw, flags=re.S)


def blank_str(s):
    return re.sub(r"[^\n]", " ", s)


def strings_only(code):
    out = list(blank_str(code))
    for m in re.finditer(r"\"(?:[^\"\\\n]|\\.)*\"|'(?:[^'\\\n]|\\.)*'|`(?:[^`\\]|\\.)*`", code):
        for k in range(m.start() + 1, m.end() - 1):
            out[k] = code[k]
    return "".join(out)


def plain_web(text):
    t = Text(text)
    t = t.sub(r"&[#\w]+;", lambda m: html.unescape(m.group()))
    t = t.sub(r"\u2212", "-")
    t = t.sub(r"[\u00a0\u2009\u202f\u2002\u2003\u2006\u2007\u2008\u200a]", " ")
    t = t.sub(r"---|--|\u2013|\u2014", " \u2013 ")
    t = t.sub(r"\s+", " ")
    return t


# ---------------------------------------------------------------- find result numbers in plain text

NUMBER = r"(?<![\d.])((?:(?<!\w)-)?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?:(?<!\w)-)?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)(?![\w.]?\d)"
WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred half").split()
UNIT = r"(dBs?|decibels?|%|percent|per ?cent|percentage points?|\u00d7|x|times|fold|thousands?|millions?|billions?)"
UNIT_END = r"(?:(?<=[%\u00d7])|\b)(?!\s?\d)"
WITH_UNIT = re.compile(NUMBER + r"\s?(?:-\s?)?" + UNIT + UNIT_END, re.I)
WORD_UNIT = re.compile(r"\b(" + "|".join(WORDS) + r")\s?(?:-\s?)?" + UNIT + UNIT_END, re.I)
CHAIN = re.compile(NUMBER + r"\s?(?:\w{1,9}\s)?(?:\u2013|-|to|and|or|,|/|\u00b1|\+/-|vs\.?|versus)\s?(?:from\s)?$", re.I)
ANY_NUMBER = re.compile(NUMBER)
UNITS = {"decibel": "dB", "decibels": "dB", "dbs": "dB", "percent": "%", "per cent": "%", "x": "\u00d7",
         "times": "\u00d7", "fold": "\u00d7", "percentage point": "%", "percentage points": "%",
         "thousands": "thousand", "millions": "million", "billions": "billion"}


def unit_name(u):
    return UNITS.get(u.lower(), "\u00d7" if u == "\u00d7" else ("dB" if u.lower() == "db" else u))


# A decimal glued to a letter or in a subscript (G1.37, G_{1.37}) is a number. A whole number glued to a letter is
# part of a name (V7, D28, G3, c8, x1: one letter or two, at most two digits) or one of GLUED_NAMES (CIFAR-10); glued
# by a hyphen to any other word (top-9) it is checked like any number. A length needs no space ("3pt", never "10 in").
GLUED_NAMES = ("CIFAR-", "JPEG2000", "JPEG 2000", "JPEG-2000", "log", "ln")


def glued_name(before, num, after=""):
    """True if the whole number `num`, right after the text `before`, belongs to a name and not to a result."""
    if not re.search(r"[^\W\d]\{?$|[^\W\d]-$", before) or not re.fullmatch(r"\d+", num.lstrip("-")):
        return False
    if after[:1].isalpha() and before[-1:].isalpha():
        return True  # inside an identifier (a citation key such as xu2022wireless)
    if re.search(r"_\{?$", before) and len(num) <= 2:
        return True  # a subscript index (\log_2, x_{12}), never a decimal
    if any((before + num).endswith(n) or before.endswith(n) for n in GLUED_NAMES):
        return True
    return bool(re.search(r"(?<![^\W\d_])[^\W\d_]{1,2}_?\{?$", before)) and len(num) <= 2


def find_literals(t, forced=(), skip=()):
    """[(start, end, key)] in t.s: numbers with a unit, decimals, digit-group integers, and every other whole
    number (B2). forced: raw spans whose numbers are always result numbers (siunitx). skip: raw spans of citation
    years. Not counted: a number glued to a name by a hyphen (CIFAR-10) and a length (3pt, 2em)."""
    s, found = t.s, {}
    for m in WITH_UNIT.finditer(s):
        if m.group(2).lower() == "x" and re.match(r"\d", s[m.end():m.end() + 1] or " "):
            continue
        unit = unit_name(m.group(2))
        found[m.start(1)] = (m.end(1), f"{m.group(1)} {unit}")
        head = m.start(1)
        while True:
            c = CHAIN.search(s[max(0, head - 60):head])
            if not c:
                break
            start = max(0, head - 60) + c.start(1)
            found.setdefault(start, (max(0, head - 60) + c.end(1), f"{c.group(1)} {unit}"))
            head = start
    for m in WORD_UNIT.finditer(s):
        found.setdefault(m.start(1), (m.end(1), f"{m.group(1).lower()} {unit_name(m.group(2))}"))
    for m in ANY_NUMBER.finditer(s):
        if m.start(1) in found:
            continue
        num = m.group(1)
        raw_at = t.pos[m.start(1)] if m.start(1) < len(t.pos) else -1
        if any(a <= raw_at < b for a, b in forced):
            found[m.start(1)] = (m.end(1), num)
        elif any(a <= raw_at < b for a, b in skip):
            continue
        elif "." in num and not re.match(LENGTH, s[m.end(1):m.end(1) + 13]):
            found[m.start(1)] = (m.end(1), num)
        elif "," in num:
            found[m.start(1)] = (m.end(1), num)
        elif not re.match(LENGTH, s[m.end(1):m.end(1) + 14]) and not glued_name(s[max(0, m.start(1) - 12):m.start(1)], num, s[m.end(1):m.end(1) + 1]):
            found[m.start(1)] = (m.end(1), num)
    return sorted((a, e, key) for a, (e, key) in found.items())


CITATION_YEAR = re.compile(r"(?<!\d)(?:19|20)\d\d(?!\d)(?=\)?,?\s*~?\s*\\(?:" + "|".join(CITES) + r")\b)|"
                           r"(?<=et al\.)(?:,?\s*~?\s*\(?)(?:19|20)\d\d(?!\d)|(?<=et al\.,)\s?(?:19|20)\d\d(?!\d)")


def year_spans(raw):
    """Raw spans of a year in a citation: "2019~\\cite{x}", "Xu et al. (2022)"."""
    return [(m.start(), m.end()) for m in CITATION_YEAR.finditer(raw)]


# ---------------------------------------------------------------- allowlist with context

PROBES = ("{}", "the gain reaches {}", "G is {}", "L is {}", "a loss of {}", "a gain of {}", "it is {} higher",
          "the result is {}", "PSNR of {}", "an SSIM of {}", "about {}")


SOURCE_REF = re.compile(r"((?:[\w.-]+/)*[\w.-]+\.(?:py|md|tex|tsv|txt|json|sh|swift|bib))(?::|,? lines?\s)\s*(\d+)")


def read_allowlist(path, root, fails, info=None):
    """info (optional list): gets (line number, literal, regex) of every valid line, for the STALE report."""
    allowed = {}
    plan = "".join((Path(root) / name).read_text() for name in ("PLAN.md", "DECISIONS.md")
                   if (Path(root) / name).exists())
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split(" | ")]
        if len(parts) != 3 or not all(parts):
            fails.append(f"{path}:{i}: needs three fields 'literal | context regex | reason'")
            continue
        literal, context, reason = parts
        try:
            rx = re.compile(context, re.I)
        except re.error as e:
            fails.append(f"{path}:{i}: context {context!r} is not a regex: {e}")
            continue
        number = literal.split(" ")[0]
        if number not in context.replace("\\.", ".").replace("\\-", "-"):
            fails.append(f"{path}:{i}: the context must contain the number {number!r} itself")
            continue
        if re.search(r"(?<!\\)\.[*+{?]|\\[SwWDd][*+{]|\[\^[^\]]*\][*+{]", context):
            fails.append(f"{path}:{i}: the context {context!r} has an open wildcard; write the phrase out")
            continue
        if any(rx.search(p.format(literal)) for p in PROBES):
            fails.append(f"{path}:{i}: the context {context!r} matches a bare result sentence; make it specific")
            continue
        quotes = re.findall(r'"([^"]+)"', reason)
        refs = SOURCE_REF.findall(reason)
        for name, number in refs:  # a file:line that exists is a source
            # the files of the checkout under test, else the files of this repository (a test checkout has few)
            found = [t for t in (Path(root) / name, ROOT / name) if t.is_file()]
            if not found:
                fails.append(f"{path}:{i}: the source {name}:{number} does not exist")
            elif not any(1 <= int(number) <= len(t.read_text(errors="replace").splitlines()) for t in found):
                fails.append(f"{path}:{i}: the source {name}:{number} is past the end of the file")
        if not quotes and not refs:
            fails.append(f"{path}:{i}: no source: the reason needs a quote from PLAN.md or DECISIONS.md, or a "
                         f"file:line that exists (\"file.py line 12\")")
        for quote in quotes:
            if len(quote.split()) < 3 or not re.search(r"[^\W\d_]", quote):
                fails.append(f"{path}:{i}: the quote {quote!r} is trivial: a quote has at least three words and a "
                             f"letter, so it can be found only in its own place")
            elif quote not in plan:
                fails.append(f"{path}:{i}: the quote {quote!r} is not in PLAN.md or DECISIONS.md")
        allowed.setdefault(literal, []).append(rx)
        if info is not None:
            info.append((i, literal, rx))
    return allowed


def context_spans(t, allowed):
    """Spans of every allowlist phrase in t.s: a number inside a vetted phrase (the 64 of "N = 64 is 25 % of k")
    is part of it."""
    return [(m.start(), m.end()) for rxs in allowed.values() for rx in rxs for m in rx.finditer(t.s)]


# Design grid points, from jscc/experiments.py: an SNR of an evaluation grid right after the word SNR, and a V2
# offset right after epsilon or "offset". "at an SNR of 10 dB" passes; "G stays at 10 dB" does not.
GRID_SNRS = {f"{int(x)} dB" for grid in SUITE_SNRS.values() for x in grid}
GRID_OFFSETS = {f"{e:d} dB" for e in OFFSETS + (0,)} | {f"+{e:d} dB" for e in OFFSETS if e > 0}
LIST = r"(?:[+-]?\d+(?: dB)?(?:, | and | or | to | \u2013 |, and ))*[+-]?\d+ dB"
# Only a position: "at an SNR of 10 dB", "with an offset of 2 dB", "for ε = 2 dB". Never a size: the word right
# before or after may not be a comparison ("at an SNR of 3 dB lower", "a gain at an SNR of 3 dB").
GRID_CONTEXT = re.compile(r"\bat (?:an? |the |each |every )?(?:(?:average|true|test|channel|mean|received) )?"
                          r"SNRs? (?:of |= ?)" + LIST, re.I)
OFFSET_CONTEXT = re.compile(r"\b(?:with|at|for|under) (?:an? |the |each |every )?(?:(?:\u03b5|offsets?) ?(?:of |= ?)?)"
                            + LIST, re.I)
COMPARISON = re.compile(r"(?:gains?|loss(?:es)?|lower|higher|more|less|better|worse|differences?|improvements?|"
                        r"above|below|smaller|larger|greater|fewer|gaps?|advantages?|penalty|penalties|savings?|saves?|saved|"
                        r"improv(?:es?|ed)|"
                        r"costs?|costing|equals?|reach(?:es)?|drop(?:s|ped|ping)?|rises?|"
                        r"(?:de|in)creas(?:es?|ed|ing)|exceed(?:s|ed|ing)?|outperform(?:s|ed|ing)?|beat(?:s|ing|en)?|ahead|"
                        r"cross(?:es|ed|ing)?|degrad(?:es?|ed|ing|ation))", re.I)
# A place in a document, not a value: "Sec. 4.2", "Table III", "Fig. 9", "pp. 1555 to 1559", "line 45". Unitless numbers
# right after the word only; "Sec. 4 gives 1.2" still fails on '1.2'.
POSITION = r"[1-9]\d*(?:\.[1-9]\d*)*[A-Za-z]?"
REFERENCE_CONTEXT = re.compile(r"\b(?:Secs?|Sections?|Figs?|Figures?|Tables?|Tabs?|Eqs?|Equations?|Appendix|Algs?|"
                               r"Algorithms?|Chapters?|Thms?|Theorems?|Lemmas?)\.? ?\(?(?:[IVX]+-)?" + POSITION +
                               r"\)?(?:(?:, | and | to | \u2013 )\(?" + POSITION + r"\)?)*|"
                               r"(?:\bpp?\. ?|\blines? )[1-9]\d*(?:(?:, | and | to | \u2013 |-)[1-9]\d*)*(?!\.?\d)")


ABBREVIATIONS = {"sec", "secs", "fig", "figs", "eq", "eqs", "tab", "al", "vs", "pp", "no", "cf", "approx", "etc", "e.g",
                 "i.e", "ref", "refs", "eqn", "thm", "alg", "app"}


# TeX that ends a sentence without a full stop: a blank line, a heading, a caption, a list item, a table cell or row,
# an environment, a preamble command or a TODO box.
BREAK = re.compile(r"\n\s*\n|&|\\(?:section|subsection|subsubsection|paragraph|caption|item|begin|end|title|author|"
                   r"maketitle|newcolumntype|newcommand|renewcommand|usepackage|usetikzlibrary|input|ResultTODO|FigTODO|"
                   r"LitTODO|CiteTODO|\\)")


# The title of a heading or caption ends a sentence too, at the closing brace of its argument.
HEADING = re.compile(r"\\(?:section|subsection|subsubsection|paragraph|subparagraph|caption|title|author)(?![A-Za-z])\*?")


def heading_ends(raw):
    """Sorted positions just after the closing brace of the title argument of each heading or caption in raw."""
    ends = []
    for m in HEADING.finditer(raw):
        req = [b for a, b in args_after(raw, m.end(), n_opt=1, n_req=1) if raw[a] == "{"]
        ends += req[:1]
    return sorted(ends)


def layout_breaks(t):
    """The indices i of t.s where a sentence ends before t.s[i] because of the TeX between the characters: a BREAK,
    or the end of a heading or caption title."""
    raw = getattr(t, "raw", None)
    if raw is None:
        return ()
    if not hasattr(t, "_breaks"):
        ends = heading_ends(raw)

        def title_end(a, b):  # a heading title closes in raw(a, b]
            k = bisect.bisect_left(ends, a + 1)
            return k < len(ends) and ends[k] <= b
        t._breaks = [i for i in range(1, len(t.s)) if t.pos[i] > t.pos[i - 1]
                     and (BREAK.search(raw[t.pos[i - 1]:t.pos[i]]) or title_end(t.pos[i - 1], t.pos[i]))]
    return t._breaks


def sentence_bounds(s, start, end, breaks=()):
    """The sentence of s that holds [start, end): from the last '. ', '! ' or '? ' before it (not after an
    abbreviation such as Sec. or et al., and not inside a decimal) to the first one after it, or from one break
    index to the next. A line of text without a stop is one sentence."""
    a, b = 0, len(s)
    for m in re.finditer(r"[.!?]+(?=\s|$)", s):
        word = re.search(r"([A-Za-z.]+)$", s[max(0, m.start() - 6):m.start()])
        if word and word.group(1).lower().strip(".") in ABBREVIATIONS:
            continue
        if m.end() <= start:
            a = m.end()
        elif m.start() >= end:
            b = min(b, m.start())
            break
    for i in breaks:
        if i <= start:
            a = max(a, i)
        elif i >= end:
            b = min(b, i)
            break
    return a, b


def in_comparison_sentence(s, start, end, breaks=()):
    """M-A: a comparison word (gain, loss, lower, higher, more, less, better, worse, saves, improves, difference ...)
    anywhere in the sentence of the number."""
    a, b = sentence_bounds(s, start, end, breaks)
    return any(True for _ in re.finditer(r"\b(?:" + COMPARISON.pattern + r")\b", s[a:b], re.I))


def next_to_comparison(s, m, breaks=()):
    """The match m (a context phrase: GRID_CONTEXT, an allowlist regex) sits in a sentence with a comparison word."""
    return in_comparison_sentence(s, m.start(), m.end(), breaks)


def allowed_here(t, start, end, key, allowed, spans=None):
    if spans is not None and any(a <= start and end <= b for a, b in spans) \
            and not in_comparison_sentence(t.s, start, end, layout_breaks(t)):
        return True
    if " " not in key and any(m.start() <= start and end <= m.end() for m in REFERENCE_CONTEXT.finditer(t.s)):
        return True
    for keys, rx in ((GRID_SNRS, GRID_CONTEXT), (GRID_OFFSETS, OFFSET_CONTEXT)):
        if key in keys and any(m.start() <= start and end <= m.end() and not next_to_comparison(t.s, m, layout_breaks(t))
                               for m in rx.finditer(t.s)):
            return True
    for rx in allowed.get(key, ()):
        for m in rx.finditer(t.s):
            if m.start() <= start and end <= m.end() and not in_comparison_sentence(t.s, start, end, layout_breaks(t)):
                return True
    return False


# ---------------------------------------------------------------- LaTeX constructs that hide numbers

FORBIDDEN = ("csname", "numexpr", "fpeval", "inteval", "pgfmathparse", "pgfmathsetmacro", "pgfmathtruncatemacro",
             "pgfmathsetlengthmacro", "FPeval", "FPset", "directlua", "luaexec", "write", "immediate", "openin",
             "read", "readline", "makeatletter", "catcode", "addplot", "pgfplotstableread", "pgfplotstabletypeset",
             "csvreader", "csvautotabular", "csvautobooktabular", "DTLloaddb", "DTLloadrawdb", "DTLforeach",
             "lstinputlisting", "verbatiminput", "VerbatimInput", "includepdf", "romannumeral", "number", "the",
             "arabic", "value", "addtocounter", "stepcounter", "refstepcounter", "pgfkeys", "tikzmath",
             "ExplSyntaxOn", "fp_eval", "int_eval", "uppercase", "lowercase", "scantokens", "detokenize",
             # a value stored under a name (the hidden value of a claim that fails the claim rule or changes with the draws)
             "csuse", "UseName", "ifcsname", "expandafter", "lastnamedcs", "letcs", "cslet", "csletcs", "csdef",
             "csedef", "csgdef", "csxdef", "nameuse", "ExpandArgs", "edef",
             # characters by code, and text that TeX prints but the comment stripper cannot read
             "char", "chardef", "mathchardef", "symbol", "verb", "lstinline", "mintinline", "graphicspath")
HIDDEN = re.compile(r"claimfail@|claimdraws@")
VERBATIM = re.compile(r"\\begin\s*\{(verbatim\*?|Verbatim|BVerbatim|lstlisting|minted|comment|filecontents\*?)\}")
DEFINERS = r"\\(?:(?:re)?newcommand|providecommand|DeclareRobustCommand|(?:New|Renew|Provide|Declare)(?:Expandable)?" \
           r"DocumentCommand|def|edef|gdef|xdef|let|newrobustcmd|renewrobustcmd|setcounter|DeclareMathOperator)\*?"
DEFINER_NAME = r"\\(?:(?:re)?newcommand|providecommand)\*?\s*\{\\[A-Za-z@]+\}"
LAYOUT_PARAMS = ("arraystretch", "baselinestretch", "tabcolsep", "textfloatsep", "floatsep", "intextsep",
                 "dbltextfloatsep", "dblfloatsep", "abovecaptionskip", "belowcaptionskip", "columnsep",
                 "secnumdepth", "tocdepth", "topfraction", "bottomfraction", "textfraction", "floatpagefraction",
                 "dbltopfraction", "dblfloatpagefraction", "IEEEilabelindent")
INPUTS = re.compile(r"\\(input|include|subfile|import|subimport|includeonly|InputIfFileExists|IfFileExists|"
                    r"@input|@@input|@iinput)\s*\{([^}]*)\}(?:\{([^}]*)\})?|\\(input|@@input)\s+([^\s{}\\%]+)")
PACKAGES = re.compile(r"\\(usepackage|RequirePackage|documentclass|LoadClass)\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}")
GRAPHICS = re.compile(r"\\includegraphics\s*\*?\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}")
GRAPHIC_SUFFIXES = (".pdf", ".png", ".jpg", ".jpeg", ".eps", ".svg")
# TikZ keys that take a plain number and print nothing (every other number in an option fails)
TIKZ_NUMERIC = r"(?:x|y)?scale|rotate|(?:fill |draw |text )?opacity|line width|(?:inner|outer) (?:x|y)?sep|" \
               r"minimum (?:width|height|size)|node distance|(?:x|y)shift|bend (?:left|right)|in|out|looseness|" \
               r"text width|distance|(?:x |y )?radius|(?:start|end|delta) angle|shorten [<>]|level distance|" \
               r"sibling distance|anchor|xstep|ystep|step|samples|domain|double distance|dash pattern|thick|thin"


def tikz_options(raw, rel, fails):
    """TikZ prints the text of label=, pin= and node contents= options: a number in an option fails, except the
    plain values of geometric keys (scale=0.8, line width=1pt) and colour mixes (blue!50)."""
    for env in re.finditer(r"\\begin\s*\{tikzpicture\}.*?\\end\s*\{tikzpicture\}|\\tikz\b[^;]*;", raw, re.S):
        for opt in re.finditer(r"\[([^\[\]]*)\]", env.group()):
            rest = re.sub(r"\b(?:" + TIKZ_NUMERIC + r")\s*=\s*[-+]?(?:\d*\.)?\d+\s*(?:" + LENGTH + r")?", " ", opt.group(1))
            rest = re.sub(r"\b[A-Za-z]+!\d+(?:![A-Za-z]+(?:!\d+)?)*", " ", rest)
            rest = re.sub(r"[-+]?(?:\d*\.)?\d+\s*(?=" + LENGTH + ")", " ", rest)
            if re.search(r"\d", rest):
                fails.append(f"{rel}:{line_of(raw, env.start() + opt.start())}: a number in a TikZ option "
                             f"[{opt.group(1).strip()[:40]}]: TikZ can print it (label=, pin=); write it in node text")


def resolve_local(f, target, suffixes):
    """Existing files that target names, relative to the folder of f (with each suffix if it has none)."""
    base = f.parent / target
    cands = [base] + [base.with_name(base.name + sfx) for sfx in suffixes]
    return [c for c in cands if c.is_file()]


def figure_rows(root):
    """{path under figures/: sha256} from figures/MANIFEST.tsv, or None if there is no manifest."""
    path = Path(root) / "figures" / "MANIFEST.tsv"
    if not path.exists():
        return None
    lines = path.read_text().splitlines()
    head = lines[0].split("\t") if lines else []
    if "figure" not in head or "sha256" not in head:
        return {}
    i, j = head.index("figure"), head.index("sha256")
    return {parts[i]: parts[j] for parts in (line.split("\t") for line in lines[1:]) if len(parts) == len(head)}


def check_figure_path(f, target, root, rel, lineno, fails, what):
    """An image the document shows must be a file under figures/ with a MANIFEST.tsv row whose sha256 matches."""
    if "://" in target:
        fails.append(f"{rel}:{lineno}: {what} {target}: an image from the web is not a figure of figures/")
        return
    found = resolve_local(f, target, GRAPHIC_SUFFIXES)
    figures = (Path(root) / "figures").resolve()
    if not found:
        fails.append(f"{rel}:{lineno}: {what} {target}: no such file (deleted?)")
        return
    path = found[0].resolve()
    if not path.is_relative_to(figures):
        fails.append(f"{rel}:{lineno}: {what} {target}: not under figures/ (draw it with scripts/figures.py)")
        return
    rows = figure_rows(root) or {}
    name = path.relative_to(figures).as_posix()
    if name not in rows:
        fails.append(f"{rel}:{lineno}: {what} {target}: no row in figures/MANIFEST.tsv")
    elif hashlib.sha256(path.read_bytes()).hexdigest() != rows[name]:
        fails.append(f"{rel}:{lineno}: {what} {target}: sha256 differs from figures/MANIFEST.tsv")


def tex_constructs(raw, f, root, prefixes, rel, fails, letters=r"A-Za-z_"):
    for m in re.finditer(r"\\([" + letters + r"]+)", raw):
        if m.group(1) in FORBIDDEN or m.group(1).lstrip("@") in FORBIDDEN or m.group(1).startswith("@"):
            fails.append(f"{rel}:{line_of(raw, m.start())}: \\{m.group(1)} can compute, read or hide numbers; "
                         f"it is not allowed in a scanned source")
    for m in HIDDEN.finditer(raw):
        fails.append(f"{rel}:{line_of(raw, m.start())}: {m.group()} names the hidden value of a claim that fails "
                     f"the rule or changes with the draws; print it only through \\FailedClaim or \\DrawSensitiveClaim")
    for m in VERBATIM.finditer(raw):
        fails.append(f"{rel}:{line_of(raw, m.start())}: the {m.group(1)} environment prints text the check cannot read")
    tikz_options(raw, rel, fails)
    if "^^" in raw:
        fails.append(f"{rel}: ^^ character codes are not allowed")
    for m in re.finditer(DEFINERS, raw):
        spans = args_after(raw, m.end(), 3, 3)
        name_m = re.match(r"\s*\{?\s*\\([A-Za-z@]+)", raw[m.end():])
        name = name_m.group(1) if name_m else ""
        if m.group().lstrip("\\").startswith("setcounter"):
            name = re.match(r"\s*\{([^}]*)\}", raw[m.end():]).group(1) if re.match(r"\s*\{", raw[m.end():]) else ""
        if m.group().lstrip("\\").startswith(("def", "edef", "gdef", "xdef", "let")):
            rest = raw[m.end():]
            end = rest.find("\n")
            first = rest[:end if end >= 0 else len(rest)]
            if "{" in first:
                b = balanced(rest, rest.index("{"))
                body = rest[:b] if b else first
            else:
                body = first
        else:
            body = "".join(raw[a:b] for a, b in spans[1:]) if spans else ""
            body = re.sub(r"^\s*\[\d\]", "", body)
        lineno = line_of(raw, m.start())
        reserved = name.startswith(prefixes + ("Design",)) or (name.startswith("Lit") and name != "LitTODO")
        if name in FRAMEWORK or reserved:
            fails.append(f"{rel}:{lineno}: defines \\{name} by hand: claim, literature, design and framework macros "
                         f"come only from report/numbers.tex, report/litnumbers.tex and report/design.tex")
            continue
        body = re.sub(r"#\d|\[\d\]", "", blank_layout(body))
        body = re.sub(r"(\d*\.?\d+)\s*(?=" + LENGTH + ")", "", body)
        if name not in LAYOUT_PARAMS and re.search(r"\d", body):
            fails.append(f"{rel}:{lineno}: \\{name} holds a number: a number must come from a generated macro")
    scanned = [(Path(root) / folder).resolve() for folder in FOLDERS]
    for m in INPUTS.finditer(raw):
        name = m.group(1) or m.group(4)
        target = ((m.group(3) or "") + m.group(2)) if m.group(1) else m.group(5)
        lineno = line_of(raw, m.start())
        path = f.parent / target
        resolved = [c.resolve() for c in (path, path.with_name(path.name + ".tex"))]
        if "smoke" in target.lower() or not any(any(r.is_relative_to(s) for s in scanned) for r in resolved):
            fails.append(f"{rel}:{lineno}: \\{name}{{{target}}} reads a file outside report/, poster/ and slides/")
        elif Path(target).suffix.lower() == ".bbl":
            fails.append(f"{rel}:{lineno}: \\{name}{{{target}}}: a .bbl is written by the build from refs.bib")
        elif name not in ("includeonly", "IfFileExists") and not resolve_local(f, target, (".tex",)) \
                and Path(target).stem not in GENERATED_STEMS:
            fails.append(f"{rel}:{lineno}: \\{name}{{{target}}}: the file does not exist (deleted?)")
    for m in PACKAGES.finditer(raw):
        for target in (t.strip() for t in m.group(2).split(",")):
            lineno = line_of(raw, m.start())
            local = "/" in target or "smoke" in target.lower()
            if local or resolve_local(f, target, (".sty", ".cls")):
                found = resolve_local(f, target, (".sty", ".cls"))
                if not found or not any(found[0].resolve().is_relative_to(s) for s in scanned) \
                        or "smoke" in target.lower():
                    fails.append(f"{rel}:{lineno}: \\{m.group(1)}{{{target}}} loads a file outside report/, "
                                 f"poster/ and slides/")
    for m in GRAPHICS.finditer(raw):
        check_figure_path(f, m.group(1).strip(), root, rel, line_of(raw, m.start()), fails, "\\includegraphics")


def line_of(raw, pos):
    return raw.count("\n", 0, max(0, pos)) + 1


FRAMEWORK = ("ClaimMissing", "ClaimFailsRule", "ClaimFailMark", "FailedClaim", "FailingClaimValue", "SmokeValue",
             "LitMissing", "ClaimDrawSensitive", "ClaimDrawsMark", "DrawSensitiveClaim", "DrawSensitiveValue",
             "NoClaimMark", "SeedNoteMark")


# ---------------------------------------------------------------- the check

# Every file under report/, poster/ and slides/ is a source, whatever its suffix: TeX reads any file through
# \\input. Binary files are images or fonts and are not read as text; .bib belongs to checks/check_citations.py.
TEX_LIKE = (".tex", ".sty", ".cls", ".ltx", ".def", ".cfg", ".clo", ".dtx", ".ins")
BINARY = (".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".eps", ".ps", ".ttf", ".otf", ".woff",
          ".woff2", ".zip", ".gz")


def source_files(root, fails=None):
    for folder in FOLDERS:
        for f in sorted((root / folder).rglob("*")):
            rel = f.relative_to(root)
            if f.is_dir() and f.name == "build" and fails is not None:
                fails.append(f"{rel}/: build outputs go to build/ at the top of the checkout, not into {folder}/")
            if not f.is_file() or "generated" in rel.parts or "build" in rel.parts:
                continue
            if folder == "report" and f.name in GENERATED_TEX and f.parent == root / "report":
                continue
            if f.suffix.lower() in BINARY + (".bib",):
                continue
            yield f


def generated_dirs(root):
    dirs = [root / "generated"] + [d for folder in FOLDERS for d in sorted((root / folder).rglob("generated"))]
    return [d for d in dirs if d.is_dir()]


# Poster and slides show numbers only as data-claim text checked here (generated/claims_include.html marks a
# mismatch). Nothing may load data at run time or compute a number in script code.
DATA_LOAD = re.compile(r"\bfetch\s*\(|XMLHttpRequest|\bimport\s*\(|\bimport\b[^;\n]*\bfrom\b|\brequire\s*\(|"
                       r"getJSON|\baxios\b|EventSource|WebSocket|\bnew\s+Worker\b|\battr\s*\(|"
                       r"<\s*(?:object|embed|iframe|link)\b[^>]*\b(?:data|src|href)\s*=\s*[\"']?[^\"'\s>]*\."
                       r"(?:json|csv|tsv|txt|xml|tex|dat)\b", re.I)
IMAGE_SUFFIX = r"\.(?:png|jpe?g|gif|svg|webp|pdf|eps)\b"


def web_rules(raw, suffix, f, root, rel, fails):
    for m in DATA_LOAD.finditer(raw):
        fails.append(f"{rel}:{line_of(raw, m.start())}: {m.group().strip()[:40]!r} loads data or reads a value at "
                     f"run time: poster and slides show numbers only as data-claim text (generated/claims_include.html)")
    refs = []
    if suffix in WEB or suffix in (".md", ".markdown"):
        for m in re.finditer(r"<\s*(\w+)\b([^>]*)>", raw):
            for a in re.finditer(r"\b(src|href|xlink:href|poster|data)\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s>]+)", m.group(2)):
                value = a.group(2).strip("\"'")
                if m.group(1).lower() == "script":
                    local = resolve_local(f, value, ())
                    scanned = [(Path(root) / d).resolve() for d in FOLDERS]
                    if not local or not any(local[0].resolve().is_relative_to(d) for d in scanned):
                        fails.append(f"{rel}:{line_of(raw, m.start())}: <script src={value}>: only a script under "
                                     f"poster/ or slides/ (scanned) may run")
                elif a.group(1).lower() == "src" or re.search(IMAGE_SUFFIX, value, re.I):
                    refs.append((m.start(), value))
    if suffix in (".md", ".markdown"):
        refs += [(m.start(), m.group(1)) for m in re.finditer(r"!\[[^\]]*\]\(\s*<?([^)\s>]+)", raw)]
    refs += [(m.start(), m.group(1)) for m in re.finditer(r"url\(\s*[\"']?([^\"')]+)", raw)
             if re.search(IMAGE_SUFFIX, m.group(1), re.I)]
    for at, value in refs:
        if value.startswith(("#", "data:", "mailto:")):
            continue
        check_figure_path(f, value, root, rel, line_of(raw, at), fails, "image")
    code = raw if suffix in SCRIPT else "".join(m.group(1) for m in re.finditer(
        r"<script\b[^>]*>(.*?)</script\s*>", raw, re.S | re.I))
    code = re.sub(r"/\*.*?\*/|//[^\n]*", " ", code, flags=re.S)
    code = re.sub(r"\"(?:[^\"\\\n]|\\.)*\"|'(?:[^'\\\n]|\\.)*'|`(?:[^`\\]|\\.)*`", " ", code)
    for m in re.finditer(r"(?<![\w.])\d*\.\d+(?![\w.])|(?<![\w.])\d+\s*/\s*\d+", code):
        fails.append(f"{rel}: {m.group()!r} in script code: a number may not be computed at run time")


def check_html_claims(raw, rel, table, lit, fails):
    """Verify data-claim and data-lit elements; return raw with their text blanked."""
    out = raw
    for m in re.finditer(r"<([A-Za-z][\w-]*)\b([^>]*?)\bdata-(claim|lit)\s*=\s*\"([^\"]*)\"([^>]*)>(.*?)</\1\s*>",
                         raw, re.S):
        kind, cid, inner = m.group(3), m.group(4), m.group(6)
        lineno = line_of(raw, m.start())
        if "<" in inner:
            fails.append(f"{rel}:{lineno}: data-{kind}=\"{cid}\" must hold plain text, no tags")
        else:
            entry = (table if kind == "claim" else lit).get(cid)
            text = " ".join(html.unescape(inner).split())
            if entry is None:
                fails.append(f"{rel}:{lineno}: data-{kind}=\"{cid}\" is not in generated/numbers.json")
            elif entry["status"] == "missing" or entry["text"] == "??":
                fails.append(f"{rel}:{lineno}: data-{kind}=\"{cid}\" is missing (no value)")
            elif text != entry["text"]:
                fails.append(f"{rel}:{lineno}: data-{kind}=\"{cid}\" holds {text!r}, the generated value is "
                             f"{entry['text']!r}")
        out = out[:m.start(6)] + blank_str(inner) + out[m.end(6):]
    return out


def check(root, allowlist, results=None, claims_path=None, smoke=False, lit_path=None, warn=None):
    """warn (optional list): gets the STALE allowlist lines, a warning and not a failure."""
    root, fails, plain, info = Path(root), [], [], []
    claims = load_claims_module()
    prefixes = tuple(sorted({spec["id"][0] for spec in claims.REGISTRY}))
    allowed = read_allowlist(allowlist, root if (root / "PLAN.md").exists() else ROOT, fails, info)
    results = Path(results) if results else root / "results"
    json_path = Path(claims_path) if claims_path else root / "results" / "claims.json"
    numbers_path, litnum_path = root / "report" / "numbers.tex", root / "report" / "litnumbers.tex"
    lit_path = Path(lit_path) if lit_path else root / "literature" / "lit_claims.tsv"
    stored_doc = json.loads(json_path.read_text()) if json_path.exists() else None
    stored = stored_doc["claims"] if stored_doc else None
    if stored_doc is not None and not smoke and (stored_doc.get("smoke") or stored_doc.get("seeds")):
        fails.append(f"{json_path.name}: written from test results ({stored_doc.get('smoke')}), not the main results/")
    table = claims.macro_table(stored) if stored is not None else {}
    html_table = claims.html_entries(stored, smoke) if stored is not None else {}
    try:
        lit_rows = claims.read_lit(lit_path)
    except SystemExit as e:
        fails.append(str(e))
        lit_rows = None
    lit_html = claims.lit_entries(lit_rows)

    design_path, design = root / "report" / "design.tex", {}

    def design_names():
        if "names" not in design:
            design["text"] = design_tex() if design_path.exists() else None
            design["names"] = set(re.findall(r"\\newcommand\{\\(Design[A-Za-z]+)\}", design["text"] or ""))
        return design["names"]

    for f in source_files(root, fails):
        rel = f.relative_to(root)
        try:
            raw = f.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            raw = None
        if raw is None or "\x00" in raw:
            fails.append(f"{rel}: not UTF-8 text and not an image or font: the check cannot read it")
            continue
        source = raw
        suffix = f.suffix.lower()
        if not smoke and re.search(r"SMOKE|\\SmokeValue", raw):
            fails.append(f"{rel}: holds SMOKE values or marks: test values may not reach a main source")
        if not smoke:
            for m in re.finditer(r"smoke[/\\]", raw, re.I):
                fails.append(f"{rel}:{line_of(raw, m.start())}: refers to smoke/: test outputs may not reach a main "
                             f"source")
        if suffix in WEB + SCRIPT + (".md", ".markdown"):
            web_rules(strip_html_comments(raw), suffix, f, root, rel, fails)
        skip = ()
        if suffix == ".bst":  # a BibTeX style is code: only its quoted strings print
            forced = ()
            # its comments (% outside a string) and strings that are only a number, date or version ("4",
            # "1.14", "2015/08/26": constants of the style program) do not print; any other string is text
            # (the TeX code it writes into the .bbl preamble is blanked as layout: #1, [2], \\fontdimen2)
            strings = "".join(m.group() if m.group().startswith('"') and not re.fullmatch(r'"[\d./ -]*"', m.group())
                              else blank_str(m.group())
                              for m in re.finditer(r'"[^"\n]*"|%[^\n]*|[^"%]+|"', raw))
            t = plain_tex(re.sub(r"\\fontdimen\d+", lambda m: blank_str(m.group()), blank_layout(strings)))
        elif suffix not in WEB + SCRIPT + (".md", ".markdown"):  # TeX, or any file TeX can \input
            raw = strip_tex_comments(raw)
            tex_constructs(raw, f, root, prefixes, rel, fails,
                           r"A-Za-z_@" if suffix in (".sty", ".cls", ".def", ".clo", ".dtx") else r"A-Za-z_")
            used = re.findall(r"\\([A-Za-z]+)", raw)
            for name in sorted(set(used)):
                if name.startswith("Design"):
                    if name not in design_names():
                        fails.append(f"{rel}: \\{name} is not in report/design.tex (scripts/design_numbers.py)")
                    continue
                if not name.startswith(prefixes):
                    continue
                st = table.get(name)
                if st is None:
                    fails.append(f"{rel}: \\{name} is not in report/numbers.tex")
                elif st[0] == "missing":
                    fails.append(f"{rel}: \\{name} is missing in claims.json (no rows)")
                elif st[0] == "fails_rule":
                    fails.append(f"{rel}: \\{name} fails the claim rule: it may print only as "
                                 f"\\FailedClaim{{{name}}}, with its mark")
                elif st[0] == "draw_sensitive":
                    fails.append(f"{rel}: \\{name} changes with the fading draws (D41): it may print only as "
                                 f"\\DrawSensitiveClaim{{{name}}}, with its mark")
            for m in re.finditer(r"\\FailedClaim\s*\{\s*([A-Za-z]*)\s*\}", raw):
                st = table.get(m.group(1))
                if st is None or st[0] != "fails_rule":
                    fails.append(f"{rel}:{line_of(raw, m.start())}: \\FailedClaim{{{m.group(1)}}}: not a claim that "
                                 f"fails the rule ({'unknown' if st is None else st[0]}); use \\{m.group(1)}")
            for m in re.finditer(r"\\DrawSensitiveClaim\s*\{\s*([A-Za-z]*)\s*\}", raw):
                st = table.get(m.group(1))
                if st is None or st[0] != "draw_sensitive":
                    fails.append(f"{rel}:{line_of(raw, m.start())}: \\DrawSensitiveClaim{{{m.group(1)}}}: not a claim "
                                 f"that changes with the draws ({'unknown' if st is None else st[0]})")
            forced, skip = siunitx_spans(raw), year_spans(raw)
            t = plain_tex(blank_layout(raw))
            t.raw = raw
        elif suffix in WEB + SCRIPT:
            if suffix in WEB:
                raw = check_html_claims(raw, rel, html_table, lit_html, fails)
            forced = ()
            t = plain_web(web_text(raw, suffix))
        else:  # .md
            raw = re.sub(r"<!--.*?-->", blank, raw, flags=re.S)
            if "data-claim" in raw or "data-lit" in raw:
                raw = check_html_claims(raw, rel, html_table, lit_html, fails)
            forced = siunitx_spans(raw)
            t = plain_tex(raw)
        plain.append(t.s)
        spans = context_spans(t, allowed)
        for start, end, key in find_literals(t, forced, skip):
            if not allowed_here(t, start, end, key, allowed, spans):
                lineno = line_of(source, t.pos[start])
                fails.append(f"{rel}:{lineno}: {key!r} is typed by hand: use a generated macro (or data-claim), or "
                             f"list it in the allowlist with its context if it is a design constant")

    # Generated files: regenerate and compare, never trust.
    if stored is not None:
        fresh = claims.all_claims(results, stored_doc.get("seeds"))
        if json.dumps(fresh, sort_keys=True) != json.dumps(stored, sort_keys=True):
            fails.append(f"{json_path.name} differs from the result CSV files in {results}: run scripts/claims.py")
    smoke_tag = stored_doc.get("smoke") if stored_doc and smoke else None
    if numbers_path.exists() or stored is not None:
        if not numbers_path.exists() or stored is None:
            fails.append("report/numbers.tex and claims.json must exist together: run scripts/claims.py")
        elif numbers_path.read_text() != claims.numbers_tex(stored, smoke_tag):
            fails.append("report/numbers.tex differs from claims.json: run scripts/claims.py")
    if design_path.exists():
        design_names()
        if design_path.read_text() != design["text"]:
            fails.append("report/design.tex differs from the code: run scripts/design_numbers.py")
    if litnum_path.exists() and litnum_path.read_text() != claims.litnumbers_tex(lit_rows, smoke_tag):
        fails.append(f"report/litnumbers.tex differs from {lit_path.name}: run scripts/claims.py")
    expected = claims.generated_files(stored or [], lit_rows, smoke_tag)
    for d in generated_dirs(root):
        for g in sorted(p for p in d.rglob("*") if p.is_file()):
            rel = g.relative_to(root)
            if g.name not in expected:
                fails.append(f"{rel}: no generator writes this file; generated/ holds only {sorted(expected)}")
            elif stored is None:
                fails.append(f"{rel}: exists without claims.json: run scripts/claims.py")
            elif g.read_text() != expected[g.name]:
                fails.append(f"{rel} differs from what scripts/claims.py writes: run scripts/claims.py")
    if warn is not None:  # an allowlist line whose context matches no source text and no PDF text
        pdf_txt = root / "build" / "report" / "report.txt"
        haystack = plain + ([pdf_txt.read_text(errors="replace")] if pdf_txt.exists() else [])
        warn += [f"{allowlist}:{i}: STALE: the context of {literal!r} matches nothing in the sources"
                 f"{' and the PDF text' if pdf_txt.exists() else ''}"
                 for i, literal, rx in info if not any(rx.search(h) for h in haystack)]
    return fails


# ---------------------------------------------------------------- the PDF text of a final build (catch-all)

PDF_NUMBER = re.compile(r"(?<![\d.,/])(\d+/\d+|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\w/]|[.,]\d)")
TODO_MARKERS = ("LitTODO", "ResultTODO", "FigTODO", "CiteTODO")


def glued_in_text(text, a, b):
    """M-B in a PDF text: the integer token text[a:b] is part of a name, not a result (see glued_name)."""
    head = text[a:b].split("/")[0]  # σ2/2 is a variable with an index over 2
    if not head.isdigit():
        return False
    return glued_name(text[max(0, a - 12):a], head, text[a + len(head):a + len(head) + 1])


def number_tokens(text):
    text = re.sub(r"\\ensuremath\{-\}|\u2212", "-", text)
    return {norm_number(m.group(1)) for m in PDF_NUMBER.finditer(text)
            if not glued_in_text(text, m.start(1), m.end(1))}


def claim_budget(root):
    """M-A: {value: n}, how often the report sources use a claim macro (numbers.tex) or a literature macro
    (litnumbers.tex) that prints the value. design.tex does not count. A macro that is not used pays for nothing."""
    paths = [Path(root) / "report" / n for n in ("numbers.tex", "litnumbers.tex")]
    paths = [p for p in paths if p.exists()]
    if not paths:
        return {}
    uses = {}
    for f in source_files(Path(root)):
        if f.relative_to(root).parts[0] == "report" and f.suffix.lower() in (".tex", ".sty", ".cls") \
                and f.name not in GENERATED_TEX:
            raw = strip_tex_comments(f.read_text(errors="replace"))
            for name in re.findall(r"\\([A-Za-z]+)(?![A-Za-z])", raw):
                uses[name] = uses.get(name, 0) + 1
            # \FailedClaim{X} and \DrawSensitiveClaim{X} print the value of X: one use of X each
            for name in re.findall(r"\\(?:FailedClaim|DrawSensitiveClaim)\s*\{\s*([A-Za-z]+)\s*\}", raw):
                uses[name] = uses.get(name, 0) + 1
    budget = {}
    for path in paths:
        for m in re.finditer(r"^\\(?:newcommand\{\\([A-Za-z]+)\}|FailingClaimValue\{([A-Za-z]+)\}|DrawSensitiveValue\{"
                             r"([A-Za-z]+)\})\{(.*)\}(?:\s*%.*)?$", path.read_text(), re.M):
            name = m.group(1) or m.group(2) or m.group(3)
            if "Package" not in m.group(4):
                for v in number_tokens(m.group(4)):
                    budget[v] = budget.get(v, 0) + uses.get(name, 0)
    return budget


def norm_number(token):
    return token.replace(",", "").lstrip("+-")


def generated_values(root):
    """Every number of report/numbers.tex, litnumbers.tex and design.tex (values only, not the framework)."""
    values = set()
    for name in GENERATED_TEX:
        path = Path(root) / "report" / name
        if not path.exists():
            continue
        for m in re.finditer(r"^\\(?:newcommand\{\\[A-Za-z]+\}|FailingClaimValue\{[A-Za-z]+\}|DrawSensitiveValue\{"
                             r"[A-Za-z]+\})\{(.*)\}(?:\s*%.*)?$", path.read_text(), re.M):
            if "Package" not in m.group(1):
                values |= number_tokens(m.group(1))
    return values


def todo_uses(root):
    """[(file, line, marker)] of every use (not the definition) of a TODO marker in the report sources."""
    out = []
    for f in source_files(Path(root)):
        if f.relative_to(root).parts[0] != "report" or f.suffix.lower() in WEB + SCRIPT + (".md", ".bst"):
            continue
        raw = strip_tex_comments(f.read_text(errors="replace"))
        for m in re.finditer(r"\\(" + "|".join(TODO_MARKERS) + r")\b", raw):
            if re.search(r"(?:" + DEFINERS + r")\s*\{?$", raw[max(0, m.start() - 40):m.start()]):
                continue
            out.append((f.relative_to(root).as_posix(), line_of(raw, m.start()), m.group(1)))
    return out


class _Span:
    """The start() and end() of a match, for next_to_comparison."""
    def __init__(self, start, end):
        self._s, self._e = start, end

    def start(self):
        return self._s

    def end(self):
        return self._e


# An IEEEtran heading line ("IV. RESULTS", "C. Gain against loss", "a) Pilots"), short, on its own line.
HEADING_LINE = re.compile(r"(?:[IVX]+\.|[A-Z]\.|[a-z]\))\s+\S")


def pdf_breaks(text, flat):
    """Indices of flat.s where a sentence ends because of the layout: after a short line (title, author, heading,
    table row: under 50 characters) that ends in a digit or a closing bracket instead of a word, and before and
    after a short heading line."""
    out = []
    for i in range(1, len(flat.s)):
        if flat.pos[i] > flat.pos[i - 1] and "\n" in text[flat.pos[i - 1]:flat.pos[i]]:
            line = text[text.rfind("\n", 0, flat.pos[i - 1]) + 1:flat.pos[i - 1] + 1].strip()
            end = text.find("\n", flat.pos[i])
            following = text[flat.pos[i]:end if end >= 0 else len(text)].strip()
            if len(line) < 50 and (re.search(r"[\d)\]]$", line) or HEADING_LINE.match(line)) \
                    or len(following) < 50 and HEADING_LINE.match(following):
                out.append(i)
    return out


def check_pdf_text(text, root, allowlist, aux="", bbl="", figure_texts=(), name="report.pdf"):
    """Every number in the PDF text of a final build must be a value of a generated file (numbers.tex,
    litnumbers.tex, design.tex), or sit inside the context phrase of an allowlist line (not next to a comparison
    word; a bare allowlist literal elsewhere fails), or sit in a document position: a cited reference
    ([3]), a figure, table, section, equation or page number, the reference list (numbers of the .bbl), a grid
    point ("at an SNR of 10 dB"), or the text of an included figure. This catches a number that the source
    check cannot see (1\\relax.37, \\char49, a macro of a macro). The minus sign is not compared."""
    fails = []
    values = generated_values(root)
    allowed = read_allowlist(allowlist, Path(root) if (Path(root) / "PLAN.md").exists() else ROOT, [])
    labels = re.findall(r"\\newlabel\{[^}]*\}\{\{([^}]*)\}\{([^}]*)\}", aux)
    cites = set(re.findall(r"\\bibcite\{[^}]*\}\{(\d+)\}", aux))
    pages = {int(p) for _, p in labels if p.isdigit()}
    last_page = max(pages | {1})
    bbl_values = number_tokens(re.sub(r"\\[A-Za-z]+|\\,", " ", bbl)) | cites  # 15\,002 prints as 15 002
    figure_values = set().union(*(number_tokens(t) for t in figure_texts)) if figure_texts else set()
    text = re.sub(r"-\n", "-", text.replace("\u2212", "-"))
    refs = [m.end() for m in re.finditer(r"^\s*(?:REFERENCES|References)\s*$", text, re.M)]
    refs_start = refs[-1] if refs else len(text)
    flat = Text(text).sub(r"\s+", " ")
    positions = [(m.start(), m.end()) for m in REFERENCE_CONTEXT.finditer(flat.s)]
    positions += [(m.start(), m.end()) for m in re.finditer(r"\b(?:Fall|Spring|Summer|Winter) (?:19|20)\d\d\b", flat.s)]
    covered = [(m.start(), m.end()) for rx in (GRID_CONTEXT, OFFSET_CONTEXT) for m in rx.finditer(flat.s)]
    # An allowlist literal passes only inside the context phrase of an allowlist line (the same phrase the source
    # check uses, matched on the PDF text with its whitespace collapsed), never as a bare number elsewhere.
    allow_spans = [(m.start(), m.end()) for rxs in allowed.values() for rx in rxs for m in rx.finditer(flat.s)]
    brackets = [(m.start(), m.end(), m.group(1)) for m in re.finditer(r"\[(\d+(?:\s?[,\u2013-]\s?\d+)*)(?:,[^\]]*)?\]",
                                                                      flat.s)]
    budget = claim_budget(root)
    breaks = pdf_breaks(text, flat)
    for m in PDF_NUMBER.finditer(flat.s):
        tok, a, b = m.group(1), m.start(1), m.end(1)
        if glued_in_text(flat.s, a, b):
            continue
        value = norm_number(tok)
        parts = value.split("/") if "/" in value else [value]
        at = flat.pos[a] if a < len(flat.pos) else len(text)
        line_start, line_end = text.rfind("\n", 0, at) + 1, text.find("\n", at)
        line = text[line_start:line_end if line_end >= 0 else len(text)].strip()
        position = (value in figure_values
                    or any(x <= a and b <= y for x, y in positions)
                    or any(x <= a and b <= y and value in cites for x, y, _ in brackets)
                    or (at >= refs_start and value in bbl_values)
                    or (line == tok and tok.isdigit() and int(tok) <= last_page)
                    or (len(tok) <= 2 and line.endswith(f"({tok})") and text[at - 1:at] == "(")  # an equation number
                    or (re.fullmatch(r"(?:19|20)\d\d", value) and value in bbl_values
                        and (re.search(r"et al\.,?\s?\(?$", flat.s[max(0, a - 12):a])
                             or re.match(r"\)?,?\s?\[\d", flat.s[b:b + 5]))))
        if position:
            continue
        if in_comparison_sentence(flat.s, a, b, breaks):
            # M-A: next to a comparison word only a claim macro prints a number; one use of a macro pays for one
            # printed value, whatever else the number is (a generated value, an allowlist literal, a grid point)
            if all(budget.get(x, 0) > 0 for x in parts):
                for x in parts:
                    budget[x] -= 1
                continue
            context = flat.s[max(0, a - 30):b + 20].strip()
            fails.append(f"{name}: '{tok}' in the PDF text ({context!r}) sits in a sentence with a comparison word "
                         f"and is not the value of a claim or literature macro used in the report")
            continue
        ok = (value in values or all(x in values for x in parts)
              or any(x <= a and b <= y for x, y in allow_spans)
              or any(x <= a and b <= y for x, y in covered))
        if not ok:
            context = flat.s[max(0, a - 30):b + 20].strip()
            fails.append(f"{name}: '{tok}' in the PDF text ({context!r}) comes from no generated file, allowlist line "
                         f"or document position")
    return fails


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--allowlist", default=str(ROOT / "checks" / "literal_allowlist.txt"))
    p.add_argument("--results", default=None, help="default <root>/results")
    p.add_argument("--claims", default=None, help="default <root>/results/claims.json")
    p.add_argument("--lit", default=None, help="default <root>/literature/lit_claims.tsv")
    p.add_argument("--smoke", action="store_true", help="the outputs are SMOKE-marked test outputs")
    a = p.parse_args(argv)
    warns = []
    fails = check(a.root, a.allowlist, a.results, a.claims, a.smoke, a.lit, warns)
    for w in warns:
        print("WARN", w)
    if warns:
        print(f"WARN {len(warns)} STALE allowlist line(s): the report text no longer holds their context")
    for f in fails:
        print("FAIL", f)
    print("PASS" if not fails else f"{len(fails)} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
