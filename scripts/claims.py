"""Every number the report, poster and slides may state, computed from the result CSV files only.

  python scripts/claims.py                                   # main: results/ -> the main outputs below
  python scripts/claims.py --results smoke/results --out smoke/claims [--seeds 0] [--lit FILE]

A claim is a sum of signed terms. A term is one result row for each seed (one row for V7 and V8, which have
no seeds). The value is the mean over the seeds. Claim rule: all 3 seeds agree in sign and
the mean is larger than the range across seeds. A claim without its CSV file or one of its rows is missing:
it gets no number, and its macro prints "??" with a LaTeX warning.

Main outputs (written only when --results is the main results/ folder of this checkout):
  results/claims.json, report/numbers.tex, report/litnumbers.tex, generated/numbers.json,
  generated/claims_include.html
Any other --results needs --out DIR outside every main folder. Every value written there is marked SMOKE.

numbers.tex: \\<Id> prints the mean of a claim that passes the claim rule or has no rule (a PSNR, for
example). \\<Id>Seed<Zero|One|Two> prints the value of one seed. For a claim that fails the rule, \\<Id> and
its seed macros stop the LaTeX build with an error; the value prints only through \\FailedClaim{<Id>}, which
adds the visible mark "(fails the claim rule)". checks/check_numbers.py enforces the same in the sources.
Values print with 2 decimals (3 for LPIPS). A claim that passes the rule but would print 0.00 (its mean or a seed
value) prints all its macros with the fewest decimals from 3 up at which none is zero (field "digits").

D41: the Rayleigh claims GainMinusLossOffset{Both,Enc,Dec} take G from V1 (5 fading draws) and L from V2 (2
draws). Each such claim also gets a field "matched_draws" in claims.json: the claim with G from the first 2 values
of psnr_by_draw (the draws V2 used). If its printed mean, a printed seed value or its rule result differs,
claims.py prints a FLAG line. A claim that passes the rule (or has none) is then marked draw_sensitive: \\<Id>
stops the LaTeX build, and the value prints only through \\DrawSensitiveClaim{<Id>}, with the mark "(changes with
the fading draws, D41)". A claim that fails the rule prints only through \\FailedClaim{<Id>}, and its value then
carries both marks.

Levels with fewer than 3 seeds (adj - the best fixed model: 2 seeds; differences on Kodak: 1 seed) have no rule
result (passes_rule null) and a field "no_claim". Their macros print the value with the mark "(two seeds, no
claim)" or "(one seed, no claim)" (\\NoClaimMark).

Levels from other columns and files: FracEnergyFloor and FracSideOutside* are the CSV columns
frac_energy_floor and frac_side_outside_train_range in per cent. Train* are statistics of runs/<run>/log.csv,
read from the runs/ folder beside the results folder (largest frac_clipped, spike epochs as in spike_epochs(),
largest epoch-to-epoch loss ratio). The false-pass rate of the claim rule is in report/design.tex
(scripts/design_numbers.py, DesignRuleFalsePass).

litnumbers.tex: one \\Lit<claim_id> per row of literature/lit_claims.tsv. PLOT-READ values print "about".
"""
import argparse
import csv
from decimal import ROUND_HALF_UP, Decimal
import itertools
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jscc.guards import is_main  # noqa: E402
from jscc.experiments import CS, FIXED_SEEDS, FIXED_SNRS, OFFSETS, PILOTS, SEEDS, SUITE_SNRS, all_runs

SUITES = ("V1", "V2", "V3", "V45", "V6")
V1_SNRS, EVEN_SNRS, KODAK_SNRS = SUITE_SNRS["V1"], SUITE_SNRS["V2"], SUITE_SNRS["V45"]
AWGN_KINDS, RAYLEIGH_KINDS = ("blind", "const", "adj", "robust"), ("blind", "const", "adj", "inst")
KODAK_MODELS = AWGN_KINDS + tuple(f"fixed{s}" for s in FIXED_SNRS)
TRUE = dict(enc="true", dec="true")
NAMES = {"rayleigh": "Ray", "tile32px": "Tile", "fbl_chosen": "Finite"}
PREFIX = {"c": "C", "n": "N", "eps": "Eps", "s": "S"}


def v1(kind, **kw):
    return dict(channel="{ch}", c="{c}", kind=kind, snr_db="{snr}", **TRUE, **kw)


def v3(kind, enc, dec):
    return dict(c="{c}", kind=kind, snr_db="{snr}", enc=enc, dec=dec)


def v2(enc, dec, kind="{kind}"):
    return dict(channel="{ch}", c="{c}", kind=kind, snr_db="{snr}", enc=enc, dec=dec)


def loss(kind, enc, dec):
    return [(+1, "V3", v3(kind, "true", "true")), (-1, "V3", v3(kind, enc, dec))]


def minus(terms):
    return [(-sign, src, f) for sign, src, f in terms]


BOTH_CHANNELS = [dict(ch=("awgn",), c=CS, snr=V1_SNRS), dict(ch=("rayleigh",), c=CS, snr=V1_SNRS)]
AWGN_V3 = dict(c=CS, snr=EVEN_SNRS)
V2_MODELS = [dict(ch=("awgn",), kind=("adj", "robust"), c=CS, eps=OFFSETS, snr=EVEN_SNRS),
             dict(ch=("rayleigh",), kind=("adj", "inst"), c=CS, eps=OFFSETS, snr=EVEN_SNRS)]
OFF = "offset:{eps:+g}"
GAIN = [(+1, "V1", v1("adj")), (-1, "V1", v1("const"))]
V2_ADJ = [dict(ch=("awgn",), c=CS, eps=OFFSETS, snr=EVEN_SNRS), dict(ch=("rayleigh",), c=CS, eps=OFFSETS, snr=EVEN_SNRS)]
AWGN_V3_ADJ = dict(ch=("awgn",), **AWGN_V3)


def offset_loss(enc, dec, kind="{kind}"):
    return [(+1, "V2", v2("true", "true", kind)), (-1, "V2", v2(enc, dec, kind))]


# The sign comparison L(+eps) - L(-eps) = PSNR(-eps) - PSNR(+eps), for eps > 0 only.
POS, NEG = "offset:+{eps:g}", "offset:-{eps:g}"
V2_SIGN = [dict(g, eps=tuple(e for e in OFFSETS if e > 0)) for g in V2_MODELS]
NOT_CLAIMABLE = "no claim"  # the mark of a level that the claim rule cannot judge (fewer than 3 seeds)


RUN_PARAMS = [dict(ch=(r["channel"],), c=(r["c"],), model=(r["kind"] + ("" if r["snr"] is None else str(r["snr"])),),
                   s=(r["seed"],), name=(r["name"],)) for r in all_runs()]
SPIKE_FACTOR = 2  # a spike: the epoch's train_mse is more than SPIKE_FACTOR times that of the epoch before
TRAINING_STATS = [  # (macro name, over all runs, statistic, unit, what)
    ("TrainClipMax", False, "clip_max", "%", "runs/<run>/log.csv: largest frac_clipped over the epochs, per cent"),
    ("TrainSpikeCount", False, "spike_count", "", "runs/<run>/log.csv: number of spike epochs (train_mse more than "
     "doubles from the epoch before)"),
    ("TrainSpikeEpochs", False, "spike_epochs", "", "runs/<run>/log.csv: the spike epochs, or none"),
    ("TrainLossRatioMax", False, "ratio_max", "", "runs/<run>/log.csv: largest train_mse of an epoch over that of "
     "the epoch before"),
    ("TrainClipMaxAll", True, "clip_max", "%", "runs/*/log.csv: largest frac_clipped of any epoch of any run, per cent"),
    ("TrainSpikeRuns", True, "spike_runs", "", "runs/*/log.csv: number of runs with at least one spike epoch"),
    ("TrainFinalBestRatioMax", True, "final_ratio", "", "runs/*/log.csv: largest final train_mse over the smallest "
     "train_mse of the same run, over all runs"),
    ("TrainFinalBestRatioRun", True, "final_ratio_run", "", "runs/*/log.csv: the run with the largest final over "
     "smallest train_mse"),
    ("TrainFinalNotBestRuns", True, "final_not_best", "", "runs/*/log.csv: number of runs whose last epoch is not "
     "their epoch of smallest train_mse"),
]


def spike_epochs(mse):
    """The epochs (1 = first) whose train_mse is more than SPIKE_FACTOR times that of the epoch before. The one
    definition of a loss spike: checks/check_runs.py uses it too."""
    return [i + 1 for i in range(1, len(mse)) if mse[i] > SPIKE_FACTOR * mse[i - 1]]


def read_log(tables, name):
    """{column: [values]} of runs/<name>/log.csv beside the results folder, or None if it does not exist."""
    logs = tables.setdefault("_logs", {})
    if name not in logs:
        path = tables["_runs"] / name / "log.csv"
        rows = list(csv.DictReader(open(path))) if path.exists() else None
        logs[name] = rows and {k: [float(r[k]) for r in rows] for k in ("train_mse", "frac_clipped")}
    return logs[name]


def training(spec, p, cid, tables, seeds=None):
    """A statistic of the training records, one run (p["name"]) or all runs of jscc/experiments.py."""
    names = [p["name"]] if "name" in p else [r["name"] for r in all_runs()]
    out = dict(id=cid, what=spec["what"], value=None, unit=spec["unit"], sources=[f"runs/{n}/log.csv" for n in names],
               terms=[], seeds=None, per_seed={}, passes_rule=None, missing=None, tex=None)
    logs = {n: read_log(tables, n) for n in names}
    gone = [n for n, log in logs.items() if log is None]
    if gone:
        return dict(out, missing=f"runs/{gone[0]}/log.csv missing")
    stat, digits = spec["stat"], 2
    if stat == "clip_max":
        value = 100 * max(max(log["frac_clipped"]) for log in logs.values())
    elif stat == "ratio_max":
        mse = logs[names[0]]["train_mse"]
        value = max(b / a for a, b in zip(mse, mse[1:]))
    elif stat in ("final_ratio", "final_ratio_run"):  # review F2: the final training loss against the best
        ratios = {n: log["train_mse"][-1] / min(log["train_mse"]) for n, log in logs.items()}
        worst = max(ratios, key=ratios.get)
        if stat == "final_ratio_run":
            return dict(out, value=worst, digits=0, tex=r"\texttt{" + worst.replace("_", r"\_") + "}")
        value, digits = ratios[worst], 4
    elif stat == "final_not_best":
        value, digits = sum(log["train_mse"][-1] > min(log["train_mse"]) for log in logs.values()), 0
    elif stat == "spike_runs":
        value, digits = sum(bool(spike_epochs(log["train_mse"])) for log in logs.values()), 0
    else:
        epochs = spike_epochs(logs[names[0]]["train_mse"])
        if stat == "spike_count":
            value, digits = len(epochs), 0
        else:
            return dict(out, value=epochs, digits=0, tex=", ".join(map(str, epochs)) or "none")
    return dict(out, value=value, digits=digits, tex=tex_value(value, digits))


def best_fixed(spec, p, cid, tables, seeds=None):
    """The 3-seed mean of adj minus the FIXED_SEEDS mean of the best fixed-SNR model at
    (c, SNR). The best model is the training SNR t whose mean PSNR over FIXED_SEEDS is highest at
    this SNR (PsnrFixed): chosen on the same two seeds that measure it, which favours the fixed models. 2 seeds: a
    level that is marked as not claimable, never a rule result; no per-seed macros.
    spec["best"]: the record is the training SNR t itself."""
    fixed_spec = next(s for s in REGISTRY if s["id"][0] == "PsnrFixed")
    fixed = {t: claim(dict(spec, terms=fixed_spec["terms"]), dict(p, t=t), cid, tables, seeds) for t in FIXED_SNRS}
    gone = [f for f in fixed.values() if f["missing"]]
    if gone:
        return dict(gone[0], best_fixed=None)
    t = max(FIXED_SNRS, key=lambda x: fixed[x]["value"])
    if spec.get("best"):
        return dict(fixed[t], value=t, tex=tex_value(t, 0), per_seed={}, per_seed_tex={}, seeds=None, digits=0,
                    best_fixed=t)
    adj = claim(dict(spec, seeds=SEEDS, terms=[(+1, "V1", v1("adj"))]), p, cid, tables, seeds)
    if adj["missing"]:
        return dict(adj, best_fixed=t)
    best = fixed[t]
    value = adj["value"] - best["value"]
    terms = adj["terms"] + [dict(x, sign=-x["sign"]) for x in best["terms"]]
    return dict(adj, value=value, terms=terms, sources=sorted(set(adj["sources"]) | set(best["sources"])),
                seeds=None, per_seed={}, per_seed_tex={}, digits=2, tex=tex_value(value, 2), best_fixed=t)


# id: a fixed name, then the parameters that complete it. rule: the claim rule applies (differences only).
REGISTRY = [
    dict(id=("Psnr", "kind", "ch", "c", "snr"), what="V1: PSNR with the true SNR", seeds=SEEDS, rule=False,
         params=[dict(ch=("awgn",), kind=AWGN_KINDS, c=CS, snr=V1_SNRS),
                 dict(ch=("rayleigh",), kind=RAYLEIGH_KINDS, c=CS, snr=V1_SNRS)],
         terms=[(+1, "V1", v1("{kind}"))]),
    dict(id=("PsnrFixed", "t", "c", "snr"), what="V1: PSNR of the model trained at t dB (AWGN)",
         seeds=FIXED_SEEDS, rule=False, params=[dict(t=FIXED_SNRS, c=CS, snr=V1_SNRS)],
         terms=[(+1, "V1", dict(run="awgn_c{c}_fixed{t}_s{seed}", snr_db="{snr}", **TRUE))]),
    dict(id=("GainAdjConst", "ch", "c", "snr"), what="V1: gain G = adj - const", seeds=SEEDS, rule=True,
         params=BOTH_CHANNELS, terms=[(+1, "V1", v1("adj")), (-1, "V1", v1("const"))]),
    dict(id=("GainAdjBlind", "ch", "c", "snr"), what="V1: adj - blind", seeds=SEEDS, rule=True,
         params=BOTH_CHANNELS, terms=[(+1, "V1", v1("adj")), (-1, "V1", v1("blind"))]),
    dict(id=("GainInstAdj", "c", "snr"), what="V1: inst - adj (Rayleigh)", seeds=SEEDS, rule=True,
         params=[dict(ch=("rayleigh",), c=CS, snr=V1_SNRS)], terms=[(+1, "V1", v1("inst")), (-1, "V1", v1("adj"))]),
    dict(id=("CostRobust", "c", "snr"), what="V1: adj - robust with the true SNR (AWGN)", seeds=SEEDS, rule=True,
         params=[dict(ch=("awgn",), c=CS, snr=V1_SNRS)], terms=[(+1, "V1", v1("adj")), (-1, "V1", v1("robust"))]),
    dict(id=("LossPilot", "kind", "c", "n", "snr"), what="V3: loss L, true SNR - N pilots at both sides",
         seeds=SEEDS, rule=True, params=[dict(kind=("adj", "robust"), n=PILOTS, **AWGN_V3)],
         terms=loss("{kind}", "pilot:{n}", "pilot:{n}")),
    dict(id=("LossPilotEnergy", "kind", "c", "n", "snr"),
         what="V3: true SNR - N pilots at the encoder and the energy estimate at the decoder", seeds=SEEDS,
         rule=True, params=[dict(kind=("adj", "robust"), n=PILOTS, **AWGN_V3)],
         terms=loss("{kind}", "pilot:{n}", "energy")),
    dict(id=("LossEnergy", "kind", "c", "snr"), what="V3: true SNR - energy estimate at the decoder",
         seeds=SEEDS, rule=True, params=[dict(kind=("adj", "robust"), **AWGN_V3)],
         terms=loss("{kind}", "true", "energy")),
    dict(id=("LossQuant", "kind", "c", "snr"), what="V3: true SNR - 1 dB quantizer error at both sides",
         seeds=SEEDS, rule=True, params=[dict(kind=("adj", "robust"), **AWGN_V3)],
         terms=loss("{kind}", "quant1", "quant1")),
    dict(id=("GainMinusLoss", "c", "n", "snr"), what="V1 and V3: G - L of adj with N pilots (AWGN)",
         seeds=SEEDS, rule=True, params=[dict(ch=("awgn",), n=PILOTS, **AWGN_V3)],
         terms=GAIN + minus(loss("adj", "pilot:{n}", "pilot:{n}"))),
    # match_draws (D41): on Rayleigh, G comes from V1 with 5 fading draws and L from V2 with 2. claim()
    # also computes G from the first draws of psnr_by_draw that V2 used, and marks the claim if that changes it.
    # G - L for every other SNR source of the study design. G = adj - const (V1), L of adj from the same
    # seed. Not defined by the study design, so not here: G - L of robust or inst, and G - L with G = adj - blind.
    dict(id=("GainMinusLossPilotEnergy", "c", "n", "snr"),
         what="V1 and V3: G - L of adj, N pilots at the encoder and the energy estimate at the decoder (AWGN)",
         seeds=SEEDS, rule=True, params=[dict(n=PILOTS, **AWGN_V3_ADJ)],
         terms=GAIN + minus(loss("adj", "pilot:{n}", "energy"))),
    dict(id=("GainMinusLossEnergy", "c", "snr"),
         what="V1 and V3: G - L of adj, true SNR at the encoder and the energy estimate at the decoder (AWGN)",
         seeds=SEEDS, rule=True, params=[AWGN_V3_ADJ], terms=GAIN + minus(loss("adj", "true", "energy"))),
    dict(id=("GainMinusLossQuant", "c", "snr"), what="V1 and V3: G - L of adj, 1 dB quantizer error at both sides (AWGN)",
         seeds=SEEDS, rule=True, params=[AWGN_V3_ADJ], terms=GAIN + minus(loss("adj", "quant1", "quant1"))),
    dict(id=("GainMinusLossOffsetBoth", "ch", "c", "eps", "snr"), what="V1 and V2: G - L of adj, offset eps at both sides",
         match_draws=True, seeds=SEEDS, rule=True, params=V2_ADJ, terms=GAIN + minus(offset_loss(OFF, OFF, "adj"))),
    dict(id=("GainMinusLossOffsetEnc", "ch", "c", "eps", "snr"), what="V1 and V2: G - L of adj, offset eps at the encoder",
         match_draws=True, seeds=SEEDS, rule=True, params=V2_ADJ, terms=GAIN + minus(offset_loss(OFF, "true", "adj"))),
    dict(id=("GainMinusLossOffsetDec", "ch", "c", "eps", "snr"), what="V1 and V2: G - L of adj, offset eps at the decoder",
         match_draws=True, seeds=SEEDS, rule=True, params=V2_ADJ, terms=GAIN + minus(offset_loss("true", OFF, "adj"))),
    dict(id=("LossCutRobust", "c", "n", "snr"), what="V3: L of adj - L of robust, N pilots at both sides",
         seeds=SEEDS, rule=True, params=[dict(n=PILOTS, **AWGN_V3)],
         terms=loss("adj", "pilot:{n}", "pilot:{n}") + minus(loss("robust", "pilot:{n}", "pilot:{n}"))),
    dict(id=("LossOffsetBoth", "kind", "ch", "c", "eps", "snr"), what="V2: true SNR - offset eps at both sides",
         seeds=SEEDS, rule=True, params=V2_MODELS,
         terms=offset_loss(OFF, OFF)),
    dict(id=("LossOffsetEnc", "kind", "ch", "c", "eps", "snr"), what="V2: true SNR - offset eps at the encoder",
         seeds=SEEDS, rule=True, params=V2_MODELS,
         terms=offset_loss(OFF, "true")),
    dict(id=("LossOffsetDec", "kind", "ch", "c", "eps", "snr"), what="V2: true SNR - offset eps at the decoder",
         seeds=SEEDS, rule=True, params=V2_MODELS,
         terms=offset_loss("true", OFF)),
    dict(id=("KodakPsnr", "model", "c", "power", "snr"), what="V45: PSNR on Kodak, seed 0", seeds=(0,), rule=False,
         params=[dict(model=KODAK_MODELS, c=CS, power=("image", "tile32px"), snr=KODAK_SNRS)],
         terms=[(+1, "V45", dict(run="awgn_c{c}_{model}_s{seed}", power="{power}", snr_db="{snr}", **TRUE))]),
    dict(id=("KodakLpips", "model", "c", "power", "snr"), what="V45: LPIPS on Kodak, seed 0", seeds=(0,),
         rule=False, column="lpips", unit="", digits=3,
         params=[dict(model=KODAK_MODELS, c=CS, power=("image", "tile32px"), snr=KODAK_SNRS)],
         terms=[(+1, "V45", dict(run="awgn_c{c}_{model}_s{seed}", power="{power}", snr_db="{snr}", **TRUE))]),
    dict(id=("PsnrJpeg", "scheme", "c", "snr"), what="V7: JPEG2000 with a code at capacity or of length k",
         seeds=None, rule=False, params=[dict(scheme=("capacity", "fbl_chosen"), c=CS, snr=V1_SNRS)],
         terms=[(+1, "V7", dict(c="{c}", snr_db="{snr}", scheme="{scheme}"))]),
    dict(id=("GainAdjOverJpeg", "scheme", "c", "snr"), what="V1 and V7: adj - JPEG2000 (AWGN)", seeds=SEEDS,
         rule=True, params=[dict(ch=("awgn",), scheme=("capacity", "fbl_chosen"), c=CS, snr=V1_SNRS)],
         terms=[(+1, "V1", v1("adj")), (-1, "V7", dict(c="{c}", snr_db="{snr}", scheme="{scheme}"))]),
    dict(id=("LossDigitalOffset", "c", "eps", "snr"), what="V8: JPEG2000 with a code of length k, true SNR - offset",
         seeds=None, rule=False, params=[dict(c=CS, eps=OFFSETS, snr=EVEN_SNRS)],
         terms=[(+1, "V8", dict(c="{c}", snr_db="{snr}", source="offset:+0")),
                (-1, "V8", dict(c="{c}", snr_db="{snr}", source=OFF))]),
    dict(id=("LossDigitalPilot", "c", "n", "snr"), what="V8: JPEG2000 with a code of length k, true SNR - N pilots",
         seeds=None, rule=False, params=[dict(c=CS, n=PILOTS, snr=EVEN_SNRS)],
         terms=[(+1, "V8", dict(c="{c}", snr_db="{snr}", source="offset:+0")),
                (-1, "V8", dict(c="{c}", snr_db="{snr}", source="pilot:{n}"))]),
    # D45 (b): the digital link has no seeds, so each per-seed value is L_digital - L_adj of one adj seed and the
    # seed range comes from adj only (seed_note: every macro prints the mark \\SeedNoteMark). AWGN: the V8 link is AWGN.
    dict(id=("LossDigitalMinusAdj", "c", "eps", "snr"), seed_note="seed range from adj only",
         what="V8 and V2: L of the JPEG2000 link (true SNR - offset eps) - L of adj (AWGN, offset eps at both sides), "
         "per adj seed (D45)", seeds=SEEDS, rule=True, params=[dict(ch=("awgn",), c=CS, eps=OFFSETS, snr=EVEN_SNRS)],
         terms=[(+1, "V8", dict(c="{c}", snr_db="{snr}", source="offset:+0")),
                (-1, "V8", dict(c="{c}", snr_db="{snr}", source=OFF))] + minus(offset_loss(OFF, OFF, "adj"))),
    dict(id=("LossDigitalMinusAdjPilot", "c", "n", "snr"), seed_note="seed range from adj only",
         what="V8 and V3: L of the JPEG2000 link (true SNR - N pilots) - L of adj (AWGN, N pilots at both sides), "
         "per adj seed (D45)", seeds=SEEDS, rule=True, params=[dict(c=CS, n=PILOTS, snr=EVEN_SNRS)],
         terms=[(+1, "V8", dict(c="{c}", snr_db="{snr}", source="offset:+0")),
                (-1, "V8", dict(c="{c}", snr_db="{snr}", source="pilot:{n}"))]
         + minus(loss("adj", "pilot:{n}", "pilot:{n}"))),
    # The differences that the results text compares, each per seed with the claim rule.
    dict(id=("GainConstBlind", "ch", "c", "snr"), what="V1: const - blind", seeds=SEEDS, rule=True,
         params=BOTH_CHANNELS, terms=[(+1, "V1", v1("const")), (-1, "V1", v1("blind"))]),
    dict(id=("GainRobustAdjPilot", "c", "n", "snr"), what="V3: robust - adj, both with N pilots at both sides",
         seeds=SEEDS, rule=True, params=[dict(n=PILOTS, **AWGN_V3)],
         terms=[(+1, "V3", v3("robust", "pilot:{n}", "pilot:{n}")), (-1, "V3", v3("adj", "pilot:{n}", "pilot:{n}"))]),
    dict(id=("LossEncMinusDec", "kind", "ch", "c", "eps", "snr"),
         what="V2: L with offset eps at the encoder - L with offset eps at the decoder (D43)",
         seeds=SEEDS, rule=True, params=V2_MODELS, terms=[(+1, "V2", v2("true", OFF)), (-1, "V2", v2(OFF, "true"))]),
    dict(id=("LossSignBoth", "kind", "ch", "c", "eps", "snr"), what="V2: L(+eps) - L(-eps), offset at both sides",
         seeds=SEEDS, rule=True, params=V2_SIGN, terms=[(+1, "V2", v2(NEG, NEG)), (-1, "V2", v2(POS, POS))]),
    dict(id=("LossSignEnc", "kind", "ch", "c", "eps", "snr"), what="V2: L(+eps) - L(-eps), offset at the encoder",
         seeds=SEEDS, rule=True, params=V2_SIGN, terms=[(+1, "V2", v2(NEG, "true")), (-1, "V2", v2(POS, "true"))]),
    dict(id=("LossSignDec", "kind", "ch", "c", "eps", "snr"), what="V2: L(+eps) - L(-eps), offset at the decoder",
         seeds=SEEDS, rule=True, params=V2_SIGN, terms=[(+1, "V2", v2("true", NEG)), (-1, "V2", v2("true", POS))]),
    dict(id=("LossEnergyMinusPilotDec", "kind", "c", "n", "snr"),
         what="V3: LossPilotEnergy - LossPilot: energy estimate against N pilots at the decoder, N pilots at the encoder",
         seeds=SEEDS, rule=True, params=[dict(kind=("adj", "robust"), n=PILOTS, **AWGN_V3)],
         terms=[(+1, "V3", v3("{kind}", "pilot:{n}", "pilot:{n}")), (-1, "V3", v3("{kind}", "pilot:{n}", "energy"))]),
    # Shares that the text states, from their CSV columns, as levels in per cent (no rule).
    dict(id=("FracEnergyFloor", "kind", "c", "snr"), what="V3: share of blocks at the floor of the energy estimate "
         "(true SNR at the encoder, energy estimate at the decoder), per cent", seeds=SEEDS, rule=False, unit="%",
         column="frac_energy_floor", scale=100, params=[dict(kind=("adj", "robust"), **AWGN_V3)],
         terms=[(+1, "V3", v3("{kind}", "true", "energy"))]),
    dict(id=("FracSideOutsideInst", "c", "snr"), what="V1: share of the side values of inst outside the training "
         "range 0 to 20 dB (Rayleigh), per cent", seeds=SEEDS, rule=False, unit="%",
         column="frac_side_outside_train_range", scale=100, params=[dict(ch=("rayleigh",), c=CS, snr=V1_SNRS)],
         terms=[(+1, "V1", v1("inst"))]),
    dict(id=("FracSideOutsidePilot", "kind", "c", "n", "snr"), what="V3: share of the side values outside the "
         "training range 0 to 20 dB with N pilots at both sides, per cent", seeds=SEEDS, rule=False, unit="%",
         column="frac_side_outside_train_range", scale=100, params=[dict(kind=("adj", "robust"), n=PILOTS, **AWGN_V3)],
         terms=[(+1, "V3", v3("{kind}", "pilot:{n}", "pilot:{n}"))]),
    # Training records runs/<run>/log.csv levels, one per run, and over all runs.
    *[dict(id=(name, *(() if every else ("ch", "c", "model", "s"))), what=what, seeds=None, rule=False, unit=unit,
           custom=training, stat=stat, params=[{}] if every else RUN_PARAMS)
      for name, every, stat, unit, what in TRAINING_STATS],
    # Levels that the claim rule cannot judge (fewer than 3 seeds): each macro prints its value with the mark
    # "(two seeds, no claim)" or "(one seed, no claim)". passes_rule stays None: never a rule result.
    dict(id=("GainAdjBestFixed", "c", "snr"), what="V1: adj (3-seed mean) - the best fixed-SNR model (2-seed mean; "
         "chosen on the same 2 seeds) (AWGN)", seeds=FIXED_SEEDS, rule=False, no_claim="two seeds",
         seed_note="best fixed model chosen on the same two seeds", custom=best_fixed,
         params=[dict(ch=("awgn",), c=CS, snr=V1_SNRS)]),
    dict(id=("BestFixedSnr", "c", "snr"), what="V1: training SNR t of the best fixed-SNR model (mean over the 2 fixed "
         "seeds, AWGN)", seeds=FIXED_SEEDS, rule=False, best=True, custom=best_fixed, unit="dB",
         params=[dict(ch=("awgn",), c=CS, snr=V1_SNRS)]),
    *[dict(id=(name, "c", "power", "snr"), what=f"V45: {a} - {b} on Kodak, seed 0", seeds=(0,), rule=False,
           no_claim="one seed", params=[dict(c=CS, power=("image", "tile32px"), snr=KODAK_SNRS)],
           terms=[(sign, "V45", dict(run=f"awgn_c{{c}}_{m}_s{{seed}}", power="{power}", snr_db="{snr}", **TRUE))
                  for sign, m in ((+1, a), (-1, b))])
      for name, a, b in (("KodakGainAdjConst", "adj", "const"), ("KodakGainAdjBlind", "adj", "blind"),
                         ("KodakGainConstBlind", "const", "blind"), ("KodakCostRobust", "adj", "robust"))],
]

ONES = ("Zero One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Thirteen Fourteen Fifteen Sixteen "
        "Seventeen Eighteen Nineteen").split()
TENS = "_ _ Twenty Thirty Forty Fifty Sixty Seventy Eighty Ninety".split()


def number_word(x):
    n = int(x)
    assert n == x and abs(n) < 100, x
    word = ONES[abs(n)] if abs(n) < 20 else TENS[abs(n) // 10] + (ONES[abs(n) % 10] if abs(n) % 10 else "")
    return ("Minus" if n < 0 else "") + word


def word(name, value):
    if isinstance(value, str):
        if value in NAMES:
            return NAMES[value]
        letters, digits = re.fullmatch(r"([a-z]+)(\d*)", value).groups()
        return letters.capitalize() + (number_word(int(digits)) if digits else "")
    sign = ("Plus" if value > 0 else "") if name == "eps" else ""
    return PREFIX.get(name, "") + sign + number_word(value)


def fill(v, p):
    if not isinstance(v, str):
        return v
    m = re.fullmatch(r"\{(\w+)\}", v)
    return p[m.group(1)] if m else v.format(**p)


def norm(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)


class Table:
    def __init__(self, rows):
        self.rows, self.index = rows, {}

    def find(self, q):
        keys = tuple(sorted(q))
        if keys not in self.index:
            idx = self.index[keys] = {}
            for r in self.rows:
                idx.setdefault(tuple(norm(r.get(k)) for k in keys), []).append(r)
        return self.index[keys].get(tuple(norm(q[k]) for k in keys), [])


def source_name(src):
    return f"results/{src}/" if src in SUITES else f"results/{src}.csv"


def load_tables(results):
    results, tables = Path(results), {}
    for src in SUITES + ("V7", "V8"):
        files = sorted((results / src).glob("*.csv")) if src in SUITES else [results / f"{src}.csv"]
        files = [f for f in files if f.exists()]
        rows = [{**r, "_file": "results/" + f.relative_to(results).as_posix()} for f in files
                for r in csv.DictReader(open(f))]
        tables[src] = Table(rows) if files else None
    tables["_runs"] = results.parent / "runs"  # the training records beside the results
    return tables


def expand(spec):
    for group in spec["params"]:
        for values in itertools.product(*group.values()):
            p = dict(zip(group, values))
            yield p, spec["id"][0] + "".join(word(k, p[k]) for k in spec["id"][1:])


def passes_rule(values):
    if len(values) != len(SEEDS):
        return False
    mean = sum(values) / len(values)
    same_sign = all(v > 0 for v in values) or all(v < 0 for v in values)
    return same_sign and abs(mean) > max(values) - min(values)


def claim(spec, p, cid, tables, seeds=None):
    """seeds: a test-run override of the seed set (smoke only). A claim rule then never passes."""
    spec_seeds = spec["seeds"] if spec["seeds"] is None or seeds is None else tuple(seeds)
    out = dict(id=cid, what=spec["what"], value=None, unit=spec.get("unit", "dB"), sources=[],
               terms=[dict(sign=s, source=source_name(src), filter={k: fill(v, {**p, "seed": "{seed}"})
                                                                    for k, v in f.items()})
                      for s, src, f in spec["terms"]],
               seeds=None if spec_seeds is None else list(spec_seeds), per_seed={}, passes_rule=None,
               missing=None, tex=None)
    if spec.get("no_claim"):
        out["no_claim"] = spec["no_claim"]
    if spec.get("seed_note"):
        out["seed_note"] = spec["seed_note"]
    files, per_seed = set(), {}
    match = spec.get("match_draws") and p.get("ch") == "rayleigh"
    matched, draws = {}, set()
    for seed in spec_seeds or (None,):
        total, used = 0.0, []
        for sign, src, f in spec["terms"]:
            if tables[src] is None:
                out["missing"] = f"{source_name(src)} missing"
                return out
            q = {k: fill(v, {**p, "seed": seed}) for k, v in f.items()}
            if seed is not None and src in SUITES and "run" not in q:
                q["seed"] = seed
            rows = tables[src].find(q)
            if len(rows) != 1:
                out["missing"] = f"{len(rows)} rows in {source_name(src)} for {q}"
                return out
            cell = rows[0].get(spec.get("column", "psnr"))
            if cell in (None, ""):
                out["missing"] = f"no {spec.get('column', 'psnr')} in {rows[0]['_file']} for {q}"
                return out
            total += sign * float(cell) * spec.get("scale", 1)
            files.add(rows[0]["_file"])
            used.append((sign, src, rows[0]))
        per_seed[str(seed)] = total
        if match:
            draws |= {int(r["draws"]) for _, src, r in used if src == "V2"}
            matched[str(seed)] = used
    values = list(per_seed.values())
    out.update(value=sum(values) / len(values), sources=sorted(files), per_seed=per_seed)
    digits = spec.get("digits", 2)
    if spec["rule"]:
        out["passes_rule"] = passes_rule(values)
        if out["passes_rule"]:
            digits = visible_digits([out["value"]] + values, digits)
    out["digits"] = digits
    out["tex"] = tex_value(out["value"], digits)
    out["per_seed_tex"] = {k: tex_value(v, digits) for k, v in per_seed.items()}
    if match:
        out["matched_draws"] = matched_draws(out, matched, draws, digits, spec["rule"])
    return out


MAX_DIGITS = 6


def visible_digits(values, digits):
    """A claim that passes the rule never prints as zero. If its mean or a seed value rounds to zero at
    `digits` decimals, all its macros print with the fewest decimals from 3 up (at most MAX_DIGITS) at which none
    does. Every value of a passing claim is nonzero (same sign in every seed)."""
    def zero(d):
        return any(Decimal(fixed(v, d)) == 0 for v in values)
    if not zero(digits):
        return digits
    return next((d for d in range(max(3, digits + 1), MAX_DIGITS + 1) if not zero(d)), MAX_DIGITS)


def matched_draws(out, used, draws, digits, rule):
    """D41: the claim with each V1 term taken as the mean of the first n values of psnr_by_draw, where n is the
    draw count of the V2 rows of the same claim (fade and noise of draw d are the same in V1 and V2). changed:
    the printed mean, a printed seed value (per_seed_tex) or the claim rule result differs from the claim
    as computed from the psnr column. Both are printed with the digits of the claim."""
    if len(draws) != 1:
        return dict(draws=sorted(draws), error="the V2 rows of this claim do not share one draw count")
    n = draws.pop()
    per_seed = {}
    for seed, terms in used.items():
        total = 0.0
        for sign, src, row in terms:
            if src == "V1":
                values = [float(x) for x in row["psnr_by_draw"].split(";")]
                if len(values) < n:
                    return dict(draws=n, error=f"{row['_file']}: {len(values)} draws in psnr_by_draw, {n} needed")
                total += sign * sum(values[:n]) / n
            else:
                total += sign * float(row["psnr"])
        per_seed[seed] = total
    values = list(per_seed.values())
    m = dict(draws=n, value=sum(values) / len(values), per_seed=per_seed)
    m["tex"] = tex_value(m["value"], digits)
    m["per_seed_tex"] = {k: tex_value(v, digits) for k, v in per_seed.items()}
    m["passes_rule"] = passes_rule(values) if rule else None
    m["changed"] = (m["tex"] != out["tex"] or m["per_seed_tex"] != out["per_seed_tex"]
                    or m["passes_rule"] != out["passes_rule"])
    return m


def all_claims(results, seeds=None):
    tables = load_tables(results)
    claims = [spec.get("custom", claim)(spec, p, cid, tables, seeds) for spec in REGISTRY for p, cid in expand(spec)]
    ids = [c["id"] for c in claims]
    assert len(set(ids)) == len(ids) and all(re.fullmatch(r"[A-Za-z]+", i) for i in ids)
    names = [m[0] for c in claims for m in macros(c)]
    assert len(set(names)) == len(names)
    return claims


def fixed(value, digits):
    """The one rounding rule of every generated number (report/numbers.tex, and report/design.tex through
    scripts/design_numbers.py): `digits` decimals, half up. Python's round() and format() round half to even on
    the binary value (3.125 -> 3.12, 2.675 -> 2.67). Here the float is read as its shortest decimal form (repr),
    then rounded half up, away from zero: 3.125 -> 3.13, 2.675 -> 2.68, -2.675 -> -2.68. report/litnumbers.tex
    copies the values of literature/lit_claims.tsv as written and rounds nothing."""
    return f"{Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP):f}"


def trimmed(value, digits=2):
    """fixed() without trailing zeros: 12.50 -> 12.5, 25.00 -> 25, 0.195 -> 0.2."""
    text = fixed(value, digits)
    return text.rstrip("0").rstrip(".") if "." in text else text


def tex_value(value, digits):
    text = fixed(value, digits)
    if text.startswith("-"):
        text = text[1:] if float(text) == 0 else r"\ensuremath{-}" + text[1:]
    return text


def html_value(tex):
    tex = tex.replace(r"\ClaimDrawsMark", " " + DRAWS_MARK)
    tex = re.sub(r"\\SeedNoteMark\{([^}]*)\}", lambda m: f" ({m.group(1)})", tex)
    tex = re.sub(r"\\NoClaimMark\{([^}]*)\}", lambda m: f" ({m.group(1)}, {NOT_CLAIMABLE})", tex)
    tex = re.sub(r"\\texttt\{([^}]*)\}", lambda m: m.group(1).replace(r"\_", "_"), tex)
    return tex.replace(r"\ensuremath{-}", "−")


FAIL_MARK = "(fails the claim rule)"
DRAWS_MARK = "(changes with the fading draws, D41)"
FRAMEWORK = ("ClaimMissing", "ClaimFailsRule", "ClaimFailMark", "FailedClaim", "FailingClaimValue", "SmokeValue",
             "LitMissing", "ClaimDrawSensitive", "ClaimDrawsMark", "DrawSensitiveClaim", "DrawSensitiveValue",
             "NoClaimMark", "SeedNoteMark")


def draws_change(c):
    """D41: the claim differs (2-decimal value or rule result) when G uses the draws of L, or cannot be checked."""
    m = c.get("matched_draws")
    return bool(m and (m.get("error") or m.get("changed")))


def status(c):
    """A failed rule comes first: such a claim already prints only with its fail mark."""
    if c["missing"]:
        return "missing"
    if c["passes_rule"] is False:
        return "fails_rule"
    return "draw_sensitive" if draws_change(c) else "ok"


def macros(c):
    """(macro name, status, value text in TeX) of a claim: the mean, then one per seed (with 2 or more seeds)."""
    st = status(c)
    mark = rf"\NoClaimMark{{{c['no_claim']}}}" if c.get("no_claim") and st != "missing" else ""
    if c.get("seed_note") and st != "missing":
        mark += rf"\SeedNoteMark{{{c['seed_note']}}}"  # D45: the seed range of the value comes from adj only
    if st == "fails_rule" and draws_change(c):
        mark = r"\ClaimDrawsMark"  # Both marks, D41 here and the fail mark from \FailedClaim
    out = [(c["id"], st, c["tex"] and c["tex"] + mark)]
    if c["seeds"] and len(c["seeds"]) > 1:
        for seed in c["seeds"]:
            text = (c.get("per_seed_tex") or {}).get(str(seed))
            out.append((c["id"] + "Seed" + number_word(seed), st, text and text + mark))
    return out


def macro_table(claims):
    return {name: (st, text) for c in claims for name, st, text in macros(c)}


HEADER = "% Generated by scripts/claims.py from the result CSV files. Do not edit: run python scripts/claims.py."


def numbers_tex(claims, smoke=None):
    lines = [HEADER]
    if smoke:
        lines.append(f"% SMOKE: from {smoke}, not the main results/. Never copy this file into report/.")
    lines += [
        r"\newcommand{\ClaimMissing}[1]{\textbf{??}\PackageWarning{numbers}{claim #1 is missing}}",
        r"\newcommand{\ClaimFailsRule}[1]{\textbf{??}\PackageError{numbers}{claim #1 fails the claim rule:"
        r" write \string\FailedClaim{#1}}{}}",
        r"\newcommand{\ClaimFailMark}{\nobreakspace" + FAIL_MARK + "}",
        r"\newcommand{\FailingClaimValue}[2]{\expandafter\def\csname claimfail@#1\endcsname{#2}}",
        r"\newcommand{\FailedClaim}[1]{\ifcsname claimfail@#1\endcsname\csname claimfail@#1\endcsname\ClaimFailMark"
        r"\else\textbf{??}\PackageError{numbers}{\string\FailedClaim{#1}: #1 is not a claim that fails the rule}{}\fi}",
        r"\newcommand{\ClaimDrawSensitive}[1]{\textbf{??}\PackageError{numbers}{claim #1 changes when G uses the"
        r" fading draws of L (D41): write \string\DrawSensitiveClaim{#1}}{}}",
        r"\newcommand{\ClaimDrawsMark}{\nobreakspace" + DRAWS_MARK + "}",
        r"\newcommand{\DrawSensitiveValue}[2]{\expandafter\def\csname claimdraws@#1\endcsname{#2}}",
        r"\newcommand{\DrawSensitiveClaim}[1]{\ifcsname claimdraws@#1\endcsname\csname claimdraws@#1\endcsname"
        r"\ClaimDrawsMark\else\textbf{??}\PackageError{numbers}{\string\DrawSensitiveClaim{#1}: #1 does not change"
        r" with the draws}{}\fi}",
        r"\newcommand{\SeedNoteMark}[1]{\nobreakspace(#1)}",
        r"\newcommand{\NoClaimMark}[1]{\nobreakspace(#1, " + NOT_CLAIMABLE + ")}",
    ]
    if smoke:
        lines.append(r"\newcommand{\SmokeValue}[1]{#1\textsuperscript{SMOKE}}")
    for name, (st, text) in macro_table(claims).items():
        if st != "missing" and smoke:
            text = rf"\SmokeValue{{{text}}}"
        if st == "missing":
            lines.append(rf"\newcommand{{\{name}}}{{\ClaimMissing{{{name}}}}}")
        elif st == "fails_rule":
            lines.append(rf"\FailingClaimValue{{{name}}}{{{text}}}")
            lines.append(rf"\newcommand{{\{name}}}{{\ClaimFailsRule{{{name}}}}}")
        elif st == "draw_sensitive":
            lines.append(rf"\DrawSensitiveValue{{{name}}}{{{text}}}")
            lines.append(rf"\newcommand{{\{name}}}{{\ClaimDrawSensitive{{{name}}}}}")
        else:
            lines.append(rf"\newcommand{{\{name}}}{{{text}}}")
    return "\n".join(lines) + "\n"


def html_entries(claims, smoke=None):
    out = {}
    for name, (st, text) in macro_table(claims).items():
        if st == "missing":
            out[name] = dict(status=st, text="??")
        else:
            t = html_value(text) + (" SMOKE" if smoke else "")
            mark = {"fails_rule": " " + FAIL_MARK, "draw_sensitive": " " + DRAWS_MARK}.get(st, "")
            out[name] = dict(status=st, text=t + mark)
    return out


# Literature numbers: literature/lit_claims.tsv, one row per number taken from a paper.
LIT_COLUMNS = ("key", "claim_id", "value", "unit", "location", "quote", "status", "checked")
LIT_STATUS = ("CONFIRMED", "PLOT-READ")
# One number as printed: a sign, thousands commas, a k or M suffix, or a fraction such as 1/6 (a rate).
# \LitMissing is written by litnumbers.tex; \LitTODO is the report's marker for a sentence without a row.
LIT_RESERVED = ("Missing", "TODO")
LIT_NUMBER = re.compile(r"[-\u2212]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)[kM]?|\d+/\d+")


def read_lit(path):
    """Rows of the TSV, or None if it does not exist. Raises SystemExit on a malformed file."""
    path = Path(path)
    if not path.exists():
        return None
    rows = list(csv.reader(open(path, newline=""), delimiter="\t", quoting=csv.QUOTE_NONE))
    if not rows or tuple(h.strip() for h in rows[0]) != LIT_COLUMNS:
        raise SystemExit(f"{path}: the header must be the columns {' '.join(LIT_COLUMNS)} (tab-separated)")
    out, seen = [], set()
    for i, r in enumerate(rows[1:], 2):
        if not any(x.strip() for x in r):
            continue
        if len(r) != len(LIT_COLUMNS):
            raise SystemExit(f"{path}:{i}: {len(r)} columns, expected {len(LIT_COLUMNS)}")
        row = dict(zip(LIT_COLUMNS, (x.strip() for x in r)))
        if not re.fullmatch(r"[A-Za-z]+", row["claim_id"]):
            raise SystemExit(f"{path}:{i}: claim_id {row['claim_id']!r} must be letters only (it becomes the LaTeX "
                             f"macro \\Lit<claim_id>)")
        if row["claim_id"] in LIT_RESERVED:
            raise SystemExit(f"{path}:{i}: claim_id {row['claim_id']!r} is reserved (\\Lit{row['claim_id']} is "
                             f"not a literature number)")
        if row["claim_id"] in seen:
            raise SystemExit(f"{path}:{i}: claim_id {row['claim_id']!r} appears twice")
        seen.add(row["claim_id"])
        if row["status"] in LIT_STATUS and not LIT_NUMBER.fullmatch(row["value"]):
            raise SystemExit(f"{path}:{i}: value {row['value']!r} is not one number")
        out.append(row)
    return out


def lit_text(row, html=False):
    if row["status"] not in LIT_STATUS:
        return None
    v = row["value"].replace("\u2212", "-")
    if v.startswith("-"):
        v = ("−" if html else r"\ensuremath{-}") + v[1:]
    return ("about " if html else "about~") + v if row["status"] == "PLOT-READ" else v


def litnumbers_tex(rows, smoke=None):
    lines = ["% Generated by scripts/claims.py from literature/lit_claims.tsv. Do not edit: run python scripts/claims.py."]
    if smoke:
        lines.append(f"% SMOKE: test output, from {smoke}. Never copy this file into report/.")
    lines.append(r"\newcommand{\LitMissing}[1]{\textbf{??}\PackageWarning{litnumbers}{literature number #1 is not "
                 r"CONFIRMED or PLOT-READ}}")
    for row in rows or []:
        text = lit_text(row)
        body = rf"\LitMissing{{{row['claim_id']}}}" if text is None else text
        lines.append(rf"\newcommand{{\Lit{row['claim_id']}}}{{{body}}}   % {row['key']}, {row['location']}")
    return "\n".join(lines) + "\n"


def lit_entries(rows):
    return {"Lit" + r["claim_id"]: dict(status=r["status"], text=lit_text(r, html=True) or "??", key=r["key"],
                                        unit=r["unit"]) for r in rows or []}


def generated_files(claims, lit_rows, smoke=None):
    """{file name: text} of every file a generated/ folder may hold."""
    data = dict(generated_by="scripts/claims.py from results/claims.json and literature/lit_claims.tsv. Do not edit.",
                smoke=bool(smoke), claims=html_entries(claims, smoke), lit=lit_entries(lit_rows))
    payload = json.dumps(dict(claims={k: v for k, v in data["claims"].items()},
                              lit={k: v for k, v in data["lit"].items()}), sort_keys=True)
    include = (
        "<!-- Generated by scripts/claims.py from results/claims.json. Do not edit. Include it once, at the end of\n"
        "     the body. Each element with data-claim=\"<Id>\" or data-lit=\"Lit<Id>\" must already hold the value\n"
        "     (checks/check_numbers.py); this script marks any element whose text differs in red. -->\n"
        "<script>\n(function () {\n  var N = " + payload + ";\n"
        "  document.querySelectorAll('[data-claim],[data-lit]').forEach(function (e) {\n"
        "    var k = e.hasAttribute('data-claim') ? N.claims[e.getAttribute('data-claim')]"
        " : N.lit[e.getAttribute('data-lit')];\n"
        "    if (!k || k.status === 'missing' || k.text !== e.textContent.trim()) {\n"
        "      e.style.outline = '3px solid red'; e.title = 'value differs from generated/numbers.json';\n"
        "    }\n  });\n})();\n</script>\n")
    return {"numbers.json": json.dumps(data, indent=1, sort_keys=True) + "\n", "claims_include.html": include}


def claims_json(claims, smoke=None, seeds=None):
    rule = "all 3 seeds agree in sign and |mean| > max - min over the seeds"
    head = {"rule": rule, "smoke": smoke or False, "seeds": list(seeds) if seeds else None}
    return (json.dumps(head)[:-1] + ', "claims": [\n' + ",\n".join(json.dumps(c) for c in claims) + "\n]}\n")


MAIN_FOLDERS = ("results", "report", "generated", "figures", "poster", "slides")


def main_results(results, root=None):
    """True only for the main results/ folder of the checkout `root` (default: this checkout)."""
    root = Path(root or ROOT)
    r, m = Path(results).resolve(), (root / "results").resolve()
    return r == m and m.name == "results" and "smoke" not in m.parts


def inside_main_folder(path):
    """The main folders that path is in. A checkout root counts too: test outputs go to <out>/report and so on."""
    root = (Path(path).resolve() / "jscc" / "experiments.py").exists()
    return ["checkout root"] * root + [name for name in MAIN_FOLDERS if is_main(path, name)]


def write(path, text):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(ROOT / "results"))
    p.add_argument("--out", default=None, help="required for any --results other than the main results/")
    p.add_argument("--lit", default=None, help="literature TSV (default literature/lit_claims.tsv); main: fixed")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="test runs only: the seeds that exist")
    a = p.parse_args(argv)
    if main_results(a.results):
        flags = [f for f, on in (("--out", a.out), ("--lit", a.lit), ("--seeds", a.seeds)) if on]
        if flags:
            raise SystemExit(f"{' '.join(flags)} mark a test run: the main results/ always write the main outputs")
        out, smoke, lit = ROOT, None, ROOT / "literature" / "lit_claims.tsv"
        paths = dict(json=ROOT / "results" / "claims.json", tex=ROOT / "report" / "numbers.tex",
                     lit=ROOT / "report" / "litnumbers.tex", gen=ROOT / "generated")
    else:
        if not a.out:
            raise SystemExit(f"{a.results} is not the main results/ folder: its values may not reach report/, "
                             f"generated/ or results/. Give --out DIR, for example --out smoke/claims")
        bad = inside_main_folder(a.out)
        if bad:
            raise SystemExit(f"--out {a.out} is a main folder or inside one ({', '.join(bad)}): "
                             f"test values may not go there")
        out, smoke = Path(a.out), Path(a.results).as_posix()
        lit = Path(a.lit) if a.lit else ROOT / "literature" / "lit_claims.tsv"
        paths = dict(json=out / "claims.json", tex=out / "report" / "numbers.tex",
                     lit=out / "report" / "litnumbers.tex", gen=out / "generated")
    lit_rows = read_lit(lit)
    claims = all_claims(a.results, a.seeds)
    write(paths["json"], claims_json(claims, smoke, a.seeds))
    write(paths["tex"], numbers_tex(claims, smoke))
    write(paths["lit"], litnumbers_tex(lit_rows, smoke))
    for name, text in generated_files(claims, lit_rows, smoke).items():
        write(paths["gen"] / name, text)
    missing = sum(bool(c["missing"]) for c in claims)
    passed = sum(c["passes_rule"] is True for c in claims)
    failed = sum(c["passes_rule"] is False for c in claims)
    levels = len(claims) - missing - passed - failed
    finer = sum(c.get("digits", 2) > 2 and c["passes_rule"] is True for c in claims)
    checked = [c for c in claims if c.get("matched_draws")]
    for c in claims:
        if not c["missing"] and draws_change(c):
            m = c["matched_draws"]
            how = ("fails the claim rule: prints only as \\FailedClaim, with both marks" if status(c) == "fails_rule"
                   else "marked, prints only as \\DrawSensitiveClaim")
            seeds = "/".join((c.get("per_seed_tex") or {}).values())
            print(f"FLAG {c['id']}: " + (m["error"] + f" ({how})" if m.get("error") else
                  f"{c['tex']} (seeds {seeds}, rule {c['passes_rule']}) from the psnr column, {m['tex']} (seeds "
                  f"{'/'.join(m['per_seed_tex'].values())}, rule {m['passes_rule']}) with G from the first "
                  f"{m['draws']} draws (D41): {how}"))
    print(f"{len(claims)} claims, {missing} missing, {passed} pass and {failed} fail the claim rule, "
          f"{levels} are levels without the rule; {finer} passing claims print with 3 or more decimals (at 2 they "
          f"would print 0.00); D41: {len(checked)} Rayleigh G - L claims recomputed on the draws of "
          f"L, {sum(draws_change(c) for c in checked)} change, "
          f"{sum(status(c) == 'draw_sensitive' for c in checked)} of them pass the rule and are marked, "
          f"{sum(status(c) == 'fails_rule' and draws_change(c) for c in checked)} fail it and carry both marks"
          f"{'' if lit_rows is not None else f'; no {lit}: litnumbers.tex has no macros'}"
          f"{f' (SMOKE, written to {out})' if smoke else ''}")


if __name__ == "__main__":
    main()
