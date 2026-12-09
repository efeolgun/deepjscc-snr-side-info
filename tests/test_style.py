"""Tests of checks/check_style.py: one failing and one passing example per rule, "robust" as a model name only (D49), the
quote exemption, the allowlist, the overuse report and the word count with a math group. Registered in
tests/run_tests.py (TESTS.extend(test_style.TESTS))."""
import importlib.util
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def _style():
    spec = importlib.util.spec_from_file_location("check_style_under_test", ROOT / "checks" / "check_style.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rules(tex, level=None, allow=None):
    cs = _style()
    return sorted({h.rule for h in cs.check_tex(tex, "t.tex", allow) if level in (None, h.level)})


def fails(tex):
    return rules(tex, "FAIL")


@test
def test_style_s1_banned_words():
    assert fails("We leverage the pilots.\n") == ["S1"]
    assert fails("The result is seamless and crucial.\n") == ["S1"]
    assert fails("This is a key insight into the data.\n") == ["S1", "S2c"]
    assert fails("The test is run in order to compare.\n") == ["S1"]
    assert fails("The model not only wins but also loses.\n") == ["S1"]
    assert fails("It serves as a baseline.\n") == ["S1"]
    assert fails("Overall, the gain is small.\n") == ["S1"]
    assert fails("The gain is small and the loss is large.\n") == []
    assert fails("The key to the rule is the range.\n") == []  # "key" as a noun
    assert fails("The pilots give a landscape of values.\n") == ["S1"]


@test
def test_style_s1_robust_model_name():
    # D49: allowed only as the model name in code font (\kind, the report's macro, or \texttt)
    for tex in ("The \\kind{robust} model gets four pilots.\n", "The \\texttt{robust} model gets four pilots.\n",
                "\\begin{tabular}{l}\n\\kind{robust} \\\\\n\\end{tabular}\n"):
        assert fails(tex) == [], tex
    for tex in ("The robust model gets four pilots.\n", "The \\emph{robust} model gets four pilots.\n",
                "The \\kind{adj} model is a robust choice.\n", "\\caption{The robust model.}\n",
                "\\section{Pilots and robust training}\n", "The \\kind{adj} and robust models.\n",
                "\\begin{tabular}{l}\nrobust \\\\\n\\end{tabular}\n"):
        assert fails(tex) == ["S1"], tex


@test
def test_style_s5_overuse_report():
    cs = _style()
    tex = " ".join("The \\kind{robust} gain shows strong results here." for _ in range(10)) + " Other words differ.\n"
    hits = cs.check_tex(tex, "t.tex", collect=(sents := []))
    over = cs.overuse(sents)
    info = [h for h in over if h.level == "INFO"]
    warn = [h for h in over if h.level == "WARN"]
    words = [h.sentence for h in info]
    assert "strong" in words and "pilot" not in words and "gain" not in words and "the" not in words, words
    assert "shows" in words and len(info) <= 20
    assert "robust" in words and "robust" in {h.sentence for h in warn}  # the model name is counted, not exempt
    assert {h.sentence for h in warn} >= {"strong", "shows"}, warn  # 10 in 71 words, far above 4 per 1000
    assert "per 1000" in info[0].msg
    assert "do not swap in a rarer synonym" in warn[0].msg and "cut or merge the repeated sentence" in warn[0].msg
    # no overuse: every word once
    sents = [" ".join("q" + a + b for a in "abcdefghijklmnopqrst" for b in "abcdefghijklmnopqrst") + "."]  # 400 different words
    assert [h for h in cs.overuse(sents) if h.level == "WARN"] == []
    # INFO does not change the exit code
    assert hits == [] or all(h.level != "FAIL" or h.rule != "S5" for h in hits)


@test
def test_style_quote_exempt():
    assert fails("Wu et al. find a model ``not robust to errors'' at test time.\n") == []
    assert fails("Wu et al. find a model that is robust to errors at test time.\n") == ["S1"]
    assert fails("The authors write ``this is a crucial step---and more''.\n") == []
    assert fails("The authors write that this is a crucial step.\n") == ["S1"]
    # S3 still counts the words of a quote
    quote = " ".join(["word"] * 30)
    assert fails(f"They write ``{quote}''.\n") == ["S3"]


@test
def test_style_s2a_em_dash():
    assert fails("The gain is small---and the loss is large.\n") == ["S2a"]
    assert fails("The gain is small \u2014 and the loss is large.\n") == ["S2a"]
    assert fails("The gain is small, and the loss is large.\n") == []
    assert fails("The test uses SNRs of 0--20 dB.\n") == []  # a range is not an em dash
    assert fails("The gain is $a---b$ in dB.\n") == []  # math is one word


@test
def test_style_s2b_if_then():
    assert fails("If the seeds agree, then the sign is claimed.\n") == ["S2b"]
    assert fails("If the seeds agree, the sign is claimed.\n") == []


@test
def test_style_s2c_this_verb():
    assert fails("This shows the gain.\n") == ["S2c"]
    assert fails("These are the same.\n") == ["S2c"]
    assert fails("This gain is small.\n") == []
    assert fails("These models are the same.\n") == []
    assert fails("The gain is small. This shows the gain.\n") == ["S2c"]


@test
def test_style_s2d_three_abstract_warn():
    assert rules("The model gains accuracy, efficiency, and robustness.\n", "WARN") == ["S2d"]
    assert fails("The model gains accuracy, efficiency, and robustness.\n") == ["S1"]
    assert rules("The test uses cats, dogs, and birds.\n", "WARN") == []
    assert rules("The model gains accuracy, speed, and nothing else.\n", "WARN") == []


@test
def test_style_s2e_here():
    assert fails("Here, the gain is small.\n") == ["S2e"]
    assert fails("Here we measure the gain.\n") == ["S2e"]
    assert fails("The gain is small here.\n") == []
    assert fails("Here $G$ is the gain.\n") == []


@test
def test_style_s3_length():
    w = lambda n: " ".join(["word"] * n) + ".\n"  # noqa: E731
    assert fails(w(26)) == ["S3"] and rules(w(26), "WARN") == []
    assert fails(w(25)) == [] and rules(w(25), "WARN") == ["S3"]
    assert fails(w(21)) == [] and rules(w(21), "WARN") == ["S3"]
    assert fails(w(20)) == [] and rules(w(20), "WARN") == []


@test
def test_style_s3_math_is_one_word():
    # 24 words and one long math group: 25 words in all, not 25 + the words inside the math
    tex = "The " + " ".join(["word"] * 21) + " gain $x^2 + y^2 + z^2 + a + b + c + d + e$ here.\n"
    cs = _style()
    sentences = cs.sentences(cs.reduce_raw(tex))
    assert len(sentences) == 1 and cs.word_count(sentences[0][1]) == 25, sentences
    assert fails(tex) == [] and rules(tex, "WARN") == ["S3"]
    assert fails(tex.replace(" here", " here too")) == ["S3"]  # 26
    # display math, cites, refs and a number macro: one word or none
    tex = "The gain \\GainAdjConst{} at \\ref{sec:a}~\\cite{key1} is\n\\begin{equation}\na = b + c\n\\end{equation}\nsmall.\n"
    sent = [s for _, s in cs.sentences(cs.reduce_raw(tex))]
    assert sent == ["The gain NNNNNNNNNNNNNN at is M.", "small."] or cs.word_count(sent[0]) == 6, sent


@test
def test_style_s4_hedges_warn():
    assert rules("The loss may grow.\n", "WARN") == ["S4"] and fails("The loss may grow.\n") == []
    assert rules("The loss could grow.\n", "WARN") == ["S4"]
    assert rules("The loss would grow.\n", "WARN") == ["S4"]
    assert rules("The loss should grow.\n", "WARN") == ["S4"]
    assert rules("The loss might grow.\n", "WARN") == ["S4"]
    assert rules("The loss grows.\n", "WARN") == []
    assert rules("The report cannot claim a loss.\n", "WARN") == []


@test
def test_style_reduction():
    cs = _style()
    tex = ("\\documentclass{x}\n\\newcommand{\\foo}[1]{simply #1}\n\\begin{document}\n\\section{Intro}\n"
           "% a comment: we leverage this\nThe gain is small~\\cite[Table~II]{a}.\n"
           "\\begin{figure}\\includegraphics{a.pdf}\\caption{We delve into the data.}\\end{figure}\n"
           "\\begin{tabular}{ll}simply & value\\\\\\end{tabular}\n"
           "\\bibliographystyle{x}\n\\bibliography{y}\nWe utilize the bibliography.\n\\end{document}\n")
    got = cs.check_tex(tex, "t.tex")
    assert [(h.rule, h.line) for h in got] == [("S1", 7)], [str(h) for h in got]  # only the caption: not the macro,
    # the comment, the table or the text after the bibliography


@test
def test_style_allowlist_and_files():
    cs = _style()
    sent = "We leverage the pilots."
    assert rules(sent + "\n", "FAIL", allow={sent: "quote of the source"}) == []
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "report").mkdir()
        (d / "checks").mkdir()
        (d / "report" / "report.tex").write_text("\\begin{document}\nThe gain is small.\n\\input{part}\n"
                                                 "\\input{numbers}\n\\end{document}\n")
        (d / "report" / "part.tex").write_text("We leverage the loss.\n")
        (d / "report" / "numbers.tex").write_text("We leverage and utilize.\n")
        (d / "checks" / "style_allowlist.txt").write_text("# c\nThe gain is large. || some reason\n")
        got = [h for h in cs.check(d) if h.rule != "S5"]  # the overuse report needs a text of some length
        assert [(h.level, h.rule, h.file, h.line) for h in got] == [
            ("FAIL", "S1", "report/part.tex", 1), ("WARN", "S0", "checks/style_allowlist.txt", 0)], [str(h) for h in got]
        assert cs.main(["--root", str(d)]) == 1
        (d / "report" / "part.tex").write_text("The loss is large.\n")
        assert cs.main(["--root", str(d)]) == 0
        (d / "checks" / "style_allowlist.txt").write_text("The gain is large.\n")
        try:
            cs.read_allowlist(d / "checks" / "style_allowlist.txt")
            raise AssertionError("an allowlist line without a reason must be refused")
        except SystemExit:
            pass


@test
def test_style_s6_rare_formal_words_warn():
    for w in ("aforementioned", "henceforth", "thereby", "wherein", "whereby", "heretofore", "plethora", "myriad",
              "salient", "commence", "endeavor", "facilitate", "ascertain", "elucidate", "multifaceted",
              "juxtapose", "paradigm", "synergy"):
        tex = f"The {w} gain is small.\n"
        assert rules(tex, "WARN") == ["S6"] and fails(tex) == [], w
    assert rules("The pilot gain is small.\n", "WARN") == []
    assert rules("Wu et al. write ``a plethora of cases''.\n", "WARN") == []  # a quote keeps its source's words


@test
def test_style_s7_stock_connectors_fail():
    for c in ("As such", "That said", "In turn", "To this end", "With this in mind", "Importantly", "Interestingly",
              "Crucially", "Notably", "Ultimately", "Essentially", "Indeed", "Accordingly", "Consequently", "Hence",
              "Thus", "Furthermore", "Moreover", "Additionally", "Therefore"):
        assert "S7" in fails(f"{c}, the gain is small.\n"), c
    assert "S7" in fails("Thus the gain is small.\n")
    assert fails("The gain is small and indeed real.\n") == []  # only at the start of a sentence
    assert fails("The gain is small, as such.\n") == []
    assert fails("The gain is small. Hence, the loss is large.\n") == ["S7"]  # one use is enough, no threshold
    assert fails("The gain is small. The loss is large.\n") == []


@test
def test_style_s8_same_first_word_in_a_row():
    two = "Seeds agree at low SNR. Seeds disagree at high SNR.\n"
    assert rules(two, "WARN") == ["S8"] and fails(two) == []
    assert rules("Seeds agree here. A loss is large. Seeds differ.\n", "WARN") == []
    assert rules("Seeds agree here.\n\nSeeds differ there.\n", "WARN") == ["S8"]
    # articles repeat in normal prose and do not warn
    assert rules("The gain is small. The loss is large.\n", "WARN") == []
    assert rules("A gain is small. A loss is large.\n", "WARN") == []
