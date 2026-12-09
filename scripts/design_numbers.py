"""Design numbers of the report, computed from the code (never typed): report/design.tex.

  python scripts/design_numbers.py            # writes report/design.tex
  python scripts/design_numbers.py --check    # exit 1 if report/design.tex differs from the code

None of these is a result of the runs. Every macro is \\Design<Name>, and its comment names the function it came
from. checks/check_numbers.py accepts the macros as generated: it regenerates report/design.tex with this script
and fails if the file differs, if a \\Design macro is used that the file does not define, or if one is defined by
hand.
"""
import argparse
import inspect
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from jscc.experiments import CS, PILOTS, SEEDS  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claims import fixed, trimmed  # noqa: E402
from jscc.model import DeepJSCC  # noqa: E402
from jscc.snr import energy_snr_db, pilot_error_moments_db  # noqa: E402

CIFAR10_SIDE = 32  # CIFAR-10 images are 32 x 32 pixels (jscc/data.py, load_cifar10)
ONES = ("Zero One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Thirteen Fourteen Fifteen Sixteen "
        "Seventeen Eighteen Nineteen").split()
TENS = "_ _ Twenty Thirty Forty Fifty Sixty Seventy Eighty Ninety".split()


def word(n):
    return ONES[n] if n < 20 else TENS[n // 10] + (ONES[n % 10] if n % 10 else "")


def weights(c, attention):
    return sum(p.numel() for p in DeepJSCC(c=c, attention=attention).parameters())


def symbols(c):
    """k: complex channel symbols per CIFAR-10 image, from the encoder output (2 reals per symbol)."""
    with torch.no_grad():
        z = DeepJSCC(c=c).encoder(torch.zeros(1, 3, CIFAR10_SIDE, CIFAR10_SIDE), None)
    return z.numel() // 2


def energy_cap_db():
    """Largest estimate energy_snr_db can return: 10 log10(P / (floor P)), with its default floor and P."""
    sig = inspect.signature(energy_snr_db).parameters
    floor, P = sig["floor"].default, sig["P"].default
    return 10 * math.log10(P / (floor * P))


FALSE_PASS_TRIALS, FALSE_PASS_SEED = 4_000_000, 0


def rule_passes(v):
    """scripts/claims.py passes_rule on each row of v (one row = the values of the seeds of one claim)."""
    same_sign = (v > 0).all(axis=1) | (v < 0).all(axis=1)
    return same_sign & (np.abs(v.mean(axis=1)) > v.max(axis=1) - v.min(axis=1))


def false_pass_rate(trials=FALSE_PASS_TRIALS, seed=FALSE_PASS_SEED, chunk=1_000_000):
    """The share of claims that pass the claim rule when no true difference exists. The
    values of the len(SEEDS) seeds are drawn independently from N(0, 1) by numpy's default_rng(seed)."""
    rng, passed = np.random.default_rng(seed), 0
    for start in range(0, trials, chunk):
        passed += int(rule_passes(rng.standard_normal((min(chunk, trials - start), len(SEEDS)))).sum())
    return passed / trials


OUTSIDE_STEP_DB = 0.001  # step of the trapezoid rule over s, dB


def outside_share(step=OUTSIDE_STEP_DB):
    """D45 (c): the share of `inst` training side values outside [0, 20] dB, as a fraction. The side value
    is 10 log10(|h|^2) + s with |h|^2 ~ Exp(1) and s uniform on [0, 20] dB, so for a given s
    P(< 0) = 1 - exp(-10^(-s/10)) and P(> 20) = exp(-10^((20 - s)/10)). The mean over s is the integral of their sum
    over [0, 20] divided by 20, by the trapezoid rule on a grid of `step` dB."""
    n = round(20 / step)
    s = np.linspace(0.0, 20.0, n + 1)
    p = (1 - np.exp(-10 ** (-s / 10))) + np.exp(-10 ** ((20 - s) / 10))
    return float(((p[:-1] + p[1:]) / 2).sum() * (20 / n) / 20)


def trim(x, digits=2):
    return trimmed(x, digits)  # scripts/claims.py: the one rounding rule (half up) of every generated number


def entries():
    """(macro name, value text, source comment), in a fixed order."""
    out = []
    for c in sorted(CS):
        for attention, tag in ((False, ""), (True, "Af")):
            out.append((f"DesignWeights{tag}C{word(c)}", f"{weights(c, attention):,}",
                        f"jscc.model.DeepJSCC(c={c}, attention={attention}): sum of parameter sizes"))
    for c in sorted(CS):
        out.append((f"DesignSymbolsC{word(c)}", f"{symbols(c)}",
                    f"jscc.model.DeepJSCC(c={c}).encoder on a {CIFAR10_SIDE} x {CIFAR10_SIDE} image: output values / 2"))
    for n in PILOTS:
        bias, spread = pilot_error_moments_db(n)
        out.append((f"DesignPilotBiasN{word(n)}", fixed(bias, 2), f"jscc.snr.pilot_error_moments_db({n})[0], dB"))
        out.append((f"DesignPilotSpreadN{word(n)}", fixed(spread, 2), f"jscc.snr.pilot_error_moments_db({n})[1], dB"))
    for n in PILOTS:
        for c in sorted(CS):
            out.append((f"DesignPilotShareN{word(n)}C{word(c)}", trim(100 * n / symbols(c)),
                        f"100 N / k, k from DesignSymbolsC{word(c)} (jscc.experiments.PILOTS), percent"))
    out.append(("DesignEnergyCapDb", trim(energy_cap_db()),
                "jscc.snr.energy_snr_db: 10 log10(P / (floor P)) with its default floor and P, dB"))
    out.append(("DesignRuleFalsePass", fixed(100 * false_pass_rate(), 1),
                f"false_pass_rate(): the claim rule passes with no true difference, {FALSE_PASS_TRIALS:,} trials of {len(SEEDS)} "
                f"N(0, 1) seed values, numpy seed {FALSE_PASS_SEED}, percent"))
    out.append(("DesignInstOutsideShare", trim(100 * outside_share(), 1),
                f"outside_share(): mean over s uniform on [0, 20] dB of P(10 log10 |h|^2 + s outside [0, 20] dB), "
                f"|h|^2 ~ Exp(1), closed form, trapezoid rule with a step of {OUTSIDE_STEP_DB} dB, percent"))
    out.append(("DesignRuleFalsePassTrials", f"{FALSE_PASS_TRIALS:,}", "FALSE_PASS_TRIALS of false_pass_rate()"))
    return out


def design_tex():
    lines = ["% Generated by scripts/design_numbers.py from the code. Do not edit: run python scripts/design_numbers.py."]
    for name, value, source in entries():
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}   % {source}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="exit 1 if report/design.tex differs from the code")
    a = p.parse_args(argv)
    path = ROOT / "report" / "design.tex"
    text = design_tex()
    if a.check:
        ok = path.exists() and path.read_text() == text
        print("PASS" if ok else f"FAIL {path.relative_to(ROOT)} differs from the code: run scripts/design_numbers.py")
        sys.exit(0 if ok else 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"wrote {path.relative_to(ROOT)}: {len(entries())} macros")


if __name__ == "__main__":
    main()
