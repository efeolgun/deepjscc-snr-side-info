"""Figures from results/ into figures/ (PDF for the report, PNG for slides and poster).

  python scripts/figures.py [--only NAME ...]                                   # main: results/ -> figures/
  python scripts/figures.py --draft [--only NAME ...]                           # main, before the results are final
  python scripts/figures.py --results smoke/results --out smoke/figures --seeds 0 [--only v1_rayleigh]

Every point reads exactly one result row per seed (the lookup rule of scripts/claims.py). A duplicate row, a
missing seed, a missing SNR or a missing CSV file stops that figure: nothing is averaged over what exists.
figures/ is written only from the main results/ folder, with the figure code committed. Any other --results
needs --out outside every main folder, and each figure carries a SMOKE mark. Each run updates <out>/MANIFEST.tsv:
figure file, its sha256, the sha256 of each input CSV, the git commit, the results folder and the check: main
figures need checks/check_results.py --final to pass ("final"); --draft skips that and marks every figure DRAFT
("draft"); test runs are "test".
checks/check_figures.py (run by the pre-commit hook) compares figures/ with the manifest.
PDF and PNG files carry no creation date, so a redraw from the same CSV files and code is byte-identical.
"""
import argparse
import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from jscc.common import ROOT
from jscc.experiments import FIXED_SEEDS, FIXED_SNRS, OFFSETS, PILOTS, SEEDS, SUITE_SNRS

_spec = importlib.util.spec_from_file_location("claims_for_figures", Path(__file__).resolve().parent / "claims.py")
claims = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(claims)

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"adj": "#257de0", "const": "#f47230", "robust": "#00b894", "inst": "#6a4ce2", "blind": "#8c8c8c"}
LABEL = {"adj": "adj (true SNR)", "const": "const (SNR input fixed)", "robust": "robust (trained with 4 pilots)",
         "inst": "inst (instantaneous SNR)", "blind": "blind (no attention)"}
COL1, COL2 = 3.5, 7.16

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.4, "legend.frameon": False, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})


class Missing(Exception):
    pass


class Data:
    """Strict row access: exactly one row per lookup; records the CSV files it read."""

    def __init__(self, tables, seeds=None):
        self.tables, self.used = tables, set()
        self.seeds, self.fixed_seeds = tuple(seeds or SEEDS), tuple(seeds or FIXED_SEEDS)

    def one(self, src, column="psnr", **q):
        t = self.tables[src]
        if t is None:
            raise Missing(f"{claims.source_name(src)} missing")
        rows = t.find(q)
        if len(rows) != 1:
            raise Missing(f"{len(rows)} rows in {claims.source_name(src)} for {q} (exactly 1 needed)")
        self.used.add(rows[0]["_file"])
        return float(rows[0][column])

    def grid(self, src, snrs, seeds=None, **q):
        """[seed, snr] array; every seed and every SNR must have exactly one row."""
        seeds = self.seeds if seeds is None else seeds
        return np.array([[self.one(src, seed=sd, snr_db=s, **q) for s in snrs] for sd in seeds])


DRAFT_MARKER = "jscc-draft-figure"  # also in checks/check_figures.py


def save(fig, out, name, smoke):
    """smoke: False, or the mark to print across the figure ("SMOKE" for test runs, "DRAFT" for draft figures)."""
    if smoke:
        mark = smoke if isinstance(smoke, str) else "SMOKE"
        fig.text(0.5, 0.5, mark, fontsize=40, color="#d62728", alpha=0.25, ha="center", va="center", rotation=20)
    # A draft figure also carries DRAFT_MARKER inside the file (PDF Subject, PNG text chunk), so that editing the
    # manifest row from draft to final cannot make it a final figure: checks/check_figures.py reads the file.
    pdf_meta, png_meta = {"CreationDate": None, "ModDate": None}, {"Software": None}
    if smoke == "DRAFT":
        pdf_meta["Subject"], png_meta["Comment"] = DRAFT_MARKER, DRAFT_MARKER
    fig.savefig(out / f"{name}.pdf", metadata=pdf_meta)
    fig.savefig(out / f"{name}.png", dpi=300, metadata=png_meta)
    plt.close(fig)
    return [out / f"{name}.pdf", out / f"{name}.png"]


V1, EVEN = SUITE_SNRS["V1"], SUITE_SNRS["V3"]
TRUE = dict(enc="true", dec="true")
# L in Fig. gain_loss: every second pilot count (both ends of PILOTS), one hue light to dark with N. Seven steps of
# one hue fail the ordinal step-gap check of the dataviz validator; four pass. All seven N are in gain_minus_loss.
L_PILOTS = PILOTS[::2]
N_COLOR = dict(zip(L_PILOTS, ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")))
# Diverging: red for G < L, blue for G > L, neutral gray at zero (palette diverging pair).
DIVERGING = matplotlib.colors.LinearSegmentedColormap.from_list(
    "g_minus_l", ["#b3262a", "#ec4647", "#efefef", "#257de0", "#0e3d7e"])
FAILED_HATCH = dict(facecolor="white", edgecolor="#c4c4c4", hatch="////", lw=0)
EPS = sorted(OFFSETS + (0,))


def ruled(vals):
    """Mean over seeds and, per SNR, whether the per-seed values pass the claim rule (scripts/claims.py)."""
    return vals.mean(0), np.array([claims.passes_rule(list(vals[:, j])) for j in range(vals.shape[1])])


def rule_line(ax, xs, vals, color, label=None, seeds=True, ms=3.2, **kw):
    """Per-seed values as thin lines, their mean bold. A mean that passes the claim rule has a filled marker,
    one that fails it an open marker: a failing point is never drawn as if it were a result."""
    xs = np.asarray(xs, dtype=float)
    if seeds and len(vals) > 1:
        for row in vals:
            ax.plot(xs, row, color=color, lw=0.5, alpha=0.55, **kw)
    mean, ok = ruled(vals)
    ax.plot(xs, mean, color=color, lw=1.5, label=label, **kw)
    ax.plot(xs[ok], mean[ok], ls="none", marker="o", ms=ms, color=color, mec=color)
    ax.plot(xs[~ok], mean[~ok], ls="none", marker="o", ms=ms, mfc="white", mec=color, mew=0.9)


def rule_handles(what="mean"):
    return [plt.Line2D([], [], ls="none", marker="o", ms=3.2, color=MUTED, label=f"{what} passes the claim rule"),
            plt.Line2D([], [], ls="none", marker="o", ms=3.2, mfc="white", mec=MUTED, mew=0.9,
                       label=f"{what} fails the claim rule")]


def title(ax, c, prefix="AWGN"):
    ax.set_title(f"{prefix}, k/n = 1/{96 // c}", fontsize=8, color=INK)


def fig_v1_awgn(d, out, smoke):
    """Levels on AWGN at c = 8 (k/n = 1/12): adj (3 seeds), the four fixed models (2 seeds) and the two JPEG2000
    links of V7. One single-column panel. The k/n = 1/6 panel is not drawn: the text states those results."""
    fig, ax = plt.subplots(1, 1, figsize=(COL1, 1.76))
    c, ends = 8, {}
    for s in FIXED_SNRS:
        vals = np.array([[d.one("V1", run=f"awgn_c{c}_fixed{s}_s{sd}", snr_db=x, **TRUE) for x in V1]
                         for sd in d.fixed_seeds])
        ax.fill_between(V1, vals.min(0), vals.max(0), color="#b4b4b4", alpha=0.25, lw=0)
        ax.plot(V1, vals.mean(0), color="#b4b4b4", lw=0.9,
                label="fixed (end label: training SNR)" if s == FIXED_SNRS[0] else None)
        ends[s] = vals.mean(0)[-1]
    y = -np.inf
    for s in sorted(ends, key=ends.get):  # label positions only: at least 1.4 dB apart, so labels do not overlap
        y = max(ends[s], y + 1.4)
        ax.annotate(f"{s} dB", (V1[-1], ends[s]), xytext=(V1[-1] + 0.6, y), fontsize=6.5, color=MUTED, va="center")
    adj = d.grid("V1", V1, channel="awgn", c=c, kind="adj", **TRUE)
    ax.fill_between(V1, adj.min(0), adj.max(0), color=COLOR["adj"], alpha=0.2, lw=0)
    ax.plot(V1, adj.mean(0), color=COLOR["adj"], lw=1.5, label="adj, true SNR")
    cap = [d.one("V7", c=c, snr_db=s, scheme="capacity") for s in V1]
    fbl = [d.one("V7", c=c, snr_db=s, scheme="fbl_chosen") for s in V1]
    ax.plot(V1, cap, color=INK, ls=(0, (1, 1.5)), lw=1.0, label="JPEG2000 + code at capacity")
    ax.plot(V1, fbl, color=INK, ls="-.", lw=0.9, label="JPEG2000 + code of length k")
    title(ax, c)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("PSNR (dB)")
    ax.legend(handles=ax.get_legend_handles_labels()[0], loc="lower right", ncol=1, fontsize=6.5,
              borderaxespad=0.3, labelspacing=0.3)
    return save(fig, out, "v1_awgn", smoke)


def fig_gain_loss(d, out, smoke):
    """G = adj - const on the V1 grid and L of adj with N pilots at both sides on the V3 grid, per seed, at c = 8
    (k/n = 1/12). One single-column panel. The k/n = 1/6 panel is not drawn: the text states those results."""
    fig, ax = plt.subplots(1, 1, figsize=(COL1, 1.76))
    c = 8
    ax.axhline(0, color=MUTED, lw=0.7)
    ref = d.grid("V3", EVEN, c=c, kind="adj", **TRUE)
    for n in L_PILOTS:
        est = d.grid("V3", EVEN, c=c, kind="adj", enc=f"pilot:{n}", dec=f"pilot:{n}")
        rule_line(ax, EVEN, ref - est, N_COLOR[n], label=f"L, N = {n}", ms=2.6)
    adj, const = (d.grid("V1", V1, channel="awgn", c=c, kind=k, **TRUE) for k in ("adj", "const"))
    rule_line(ax, V1, adj - const, INK, label="G = adj − const")
    title(ax, c)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("PSNR difference (dB)")
    ax.set_ylim(top=1.55)  # room for the legend above the curves
    h, _ = ax.get_legend_handles_labels()
    ax.legend(handles=[h[-1]] + h[:-1] + rule_handles(), loc="upper right", ncol=2, fontsize=6.5,
              borderaxespad=0.3, labelspacing=0.3, columnspacing=1.0, handlelength=1.4)
    return save(fig, out, "gain_loss", smoke)


def fig_gain_minus_loss(d, out, smoke):
    """G - L of adj with N pilots on the V3 grid only (the grid of L), at c = 8 (k/n = 1/12). Hatched: the mean
    fails the claim rule. The c = 16 panel is not drawn: its passes are listed in the text (D46)."""
    fig, ax = plt.subplots(1, 1, figsize=(COL1, 1.7))
    c = 8
    adj, const = (d.grid("V1", EVEN, channel="awgn", c=c, kind=k, **TRUE) for k in ("adj", "const"))
    ref = d.grid("V3", EVEN, c=c, kind="adj", **TRUE)
    cells = [ruled((adj - const) - (ref - d.grid("V3", EVEN, c=c, kind="adj", enc=f"pilot:{n}",
                                                  dec=f"pilot:{n}"))) for n in PILOTS]
    mean = np.array([m for m, _ in cells])
    ok = np.array([o for _, o in cells])
    top = abs(mean[ok]).max()
    img = ax.imshow(np.where(ok, mean, np.nan), cmap=DIVERGING, vmin=-top, vmax=top, aspect="auto",
                    interpolation="nearest")
    for i, j in zip(*np.nonzero(~ok)):
        ax.add_patch(matplotlib.patches.Rectangle((j - 0.5, i - 0.5), 1, 1, **FAILED_HATCH))
    ax.set_xticks(range(len(EVEN)), [f"{s:g}" for s in EVEN])
    ax.set_yticks(range(len(PILOTS)), [str(n) for n in PILOTS])
    ax.set_xticks(np.arange(len(EVEN) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(PILOTS) + 1) - 0.5, minor=True)
    ax.grid(False)
    ax.grid(which="minor", color="white", lw=1.0)
    ax.tick_params(which="minor", length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    title(ax, c)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("pilots N")
    bar = fig.colorbar(img, ax=ax, fraction=0.05, pad=0.015)
    bar.set_label("G − L (dB)", fontsize=7)
    bar.outline.set_visible(False)
    hatch = matplotlib.patches.Patch(label="fails the claim rule", **FAILED_HATCH)
    fig.legend(handles=[hatch], loc="lower center", fontsize=6.5, bbox_to_anchor=(0.45, -0.27))
    return save(fig, out, "gain_minus_loss", smoke)


def fig_offsets(d, out, smoke):
    """D45: loss of the digital link (V8) against loss of adj (V2 offsets, V3 pilots) at the same c and true SNR.
    k/n = 1/6 only. The marker of a digital point gives the claim rule of L_digital - L_adj (per adj seed)."""
    c, snrs, styles = 16, (0.0, 10.0, 20.0), (":", "--", "-")
    fig, axes = plt.subplots(1, 2, figsize=(COL1, 1.8), sharey=True)
    for ax, xs, src, adj_src in ((axes[0], EPS, lambda x: f"offset:{x:+g}", "V2"),
                                 (axes[1], PILOTS, lambda x: f"pilot:{x}", "V3")):
        for s, ls in zip(snrs, styles):
            def adj(x):
                if adj_src == "V2":
                    q = TRUE if x == 0 else dict(enc=src(x), dec=src(x))
                    return np.array([d.one("V2", channel="awgn", c=c, kind="adj", seed=sd, snr_db=s, **q)
                                     for sd in d.seeds])
                return np.array([d.one("V3", c=c, kind="adj", seed=sd, snr_db=s, enc=src(x), dec=src(x))
                                 for sd in d.seeds])
            ref = adj(0) if adj_src == "V2" else np.array([d.one("V3", c=c, kind="adj", seed=sd, snr_db=s, **TRUE)
                                                            for sd in d.seeds])
            l_adj = np.array([ref - adj(x) for x in xs]).T
            top = d.one("V8", c=c, snr_db=s, source="offset:+0")
            l_dig = np.array([top - d.one("V8", c=c, snr_db=s, source=src(x)) for x in xs])
            ax.plot(xs, l_adj.mean(0), color=COLOR["adj"], ls=ls, lw=1.3)
            ax.plot(xs, l_dig, color=INK, ls=ls, lw=1.3)
            _, ok = ruled(l_dig[None, :] - l_adj)
            zero = np.array([src(x) == "offset:+0" for x in xs])  # eps = 0: both losses are 0 by definition
            xa = np.asarray(xs, dtype=float)
            ax.plot(xa[ok & ~zero], l_dig[ok & ~zero], ls="none", marker="o", ms=3, color=INK)
            ax.plot(xa[~ok & ~zero], l_dig[~ok & ~zero], ls="none", marker="o", ms=3, mfc="white", mec=INK)
        ax.axhline(0, color=MUTED, lw=0.6)
    axes[0].set_xlabel("SNR error ε (dB)")
    axes[0].set_xticks(EPS[::2])
    axes[1].set_xlabel("pilots N")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(PILOTS, [str(n) for n in PILOTS], fontsize=6)
    axes[0].set_ylabel("loss L (dB)")
    handles = [plt.Line2D([], [], color=INK, lw=1.3, label="JPEG2000 + code of length k"),
               plt.Line2D([], [], color=COLOR["adj"], lw=1.3, label="adj (mean of 3 seeds)")] + rule_handles("L digital − L adj")
    handles += [plt.Line2D([], [], color=MUTED, ls=ls, lw=1.1, label=f"SNR {s:g} dB") for s, ls in zip(snrs, styles)]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=6, bbox_to_anchor=(0.5, -0.46))
    fig.suptitle(f"AWGN, k/n = 1/{96 // c}", fontsize=8, color=INK, y=0.98)
    return save(fig, out, "offsets", smoke)


def fig_rayleigh(d, out, smoke):
    """Slow Rayleigh fading, V1: inst - adj, adj - blind and G = adj - const, per seed."""
    fig, axes = plt.subplots(1, 2, figsize=(COL1, 2.3), sharey=True)
    for ax, c in zip(axes, (16, 8)):
        v = {k: d.grid("V1", V1, channel="rayleigh", c=c, kind=k, **TRUE) for k in ("inst", "adj", "blind", "const")}
        ax.axhline(0, color=MUTED, lw=0.6)
        rule_line(ax, V1, v["inst"] - v["adj"], COLOR["adj"], label="inst − adj", ms=2.4)
        rule_line(ax, V1, v["adj"] - v["blind"], COLOR["const"], label="adj − blind", ms=2.4)
        rule_line(ax, V1, v["adj"] - v["const"], INK, label="G = adj − const", ms=2.4)
        title(ax, c, "Rayleigh")
        ax.set_xlabel("average SNR (dB)")
    axes[0].set_ylabel("PSNR difference (dB)")
    h, _ = axes[0].get_legend_handles_labels()
    fig.legend(handles=h + rule_handles(), loc="lower center", ncol=2, fontsize=6, bbox_to_anchor=(0.5, -0.27))
    return save(fig, out, "v1_rayleigh", smoke)


FIGURES = {"v1_awgn": fig_v1_awgn, "gain_loss": fig_gain_loss, "gain_minus_loss": fig_gain_minus_loss,
           "offsets": fig_offsets, "v1_rayleigh": fig_rayleigh}
# check: "final" (check_results --final passed when it was drawn), "draft" (--draft, marked DRAFT) or "test"
MANIFEST_COLUMNS = ("figure", "sha256", "inputs", "git_commit", "results", "check")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args, root=ROOT):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)


def read_manifest(path):
    path = Path(path)
    if not path.exists():
        return {}
    lines = path.read_text().splitlines()
    if not lines or tuple(lines[0].split("\t")) != MANIFEST_COLUMNS:
        raise SystemExit(f"{path}: the header must be {' '.join(MANIFEST_COLUMNS)}")
    return {r[0]: dict(zip(MANIFEST_COLUMNS, r)) for r in (line.split("\t") for line in lines[1:] if line)}


def write_manifest(path, rows):
    lines = ["\t".join(MANIFEST_COLUMNS)] + ["\t".join(rows[k][c] for c in MANIFEST_COLUMNS) for k in sorted(rows)]
    Path(path).write_text("\n".join(lines) + "\n")


def final_check(results):
    """Failures of checks/check_results.py --final on the main results/ and runs/ (empty list: complete)."""
    spec = importlib.util.spec_from_file_location("check_results_for_figures",
                                                  Path(__file__).resolve().parents[1] / "checks" / "check_results.py")
    cr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cr)
    a = argparse.Namespace(results=str(results), runs_dir=str(ROOT / "runs"), n_images=10000, tol_db=0.01,
                           final=True, suites=None)
    try:
        return cr.check(a)[0]
    except (KeyError, ValueError, OSError) as e:  # rows without the columns the check reads are not final either
        return [f"check_results could not read the results: {type(e).__name__} {e}"]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(ROOT / "results"))
    p.add_argument("--out", default=None, help="required for any --results other than the main results/")
    p.add_argument("--only", nargs="+", choices=sorted(FIGURES), default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="test runs only: the seeds that exist")
    p.add_argument("--draft", action="store_true",
                   help="main results only: draw before check_results --final passes; every figure is marked DRAFT")
    a = p.parse_args(argv)
    main_res = claims.main_results(a.results, ROOT)
    if main_res:
        flags = [f for f, on in (("--out", a.out), ("--seeds", a.seeds)) if on]
        if flags:
            raise SystemExit(f"{' '.join(flags)} mark a test run: the main results/ always draw into figures/")
        dirty = git("status", "--porcelain", "--untracked-files=no", "--", "scripts/figures.py", "scripts/claims.py",
                    "jscc").stdout.strip()
        if dirty:
            raise SystemExit(f"the figure code has uncommitted changes, commit first:\n{dirty}")
        if not a.draft:
            fails = final_check(a.results)
            if fails:
                raise SystemExit("figures for submission need checks/check_results.py --final to pass; it fails:\n  "
                                 + "\n  ".join(fails[:10]) + "\nUse --draft for draft figures, marked DRAFT")
        out, smoke, label = ROOT / "figures", "DRAFT" if a.draft else False, "results"
        check = "draft" if a.draft else "final"
    else:
        if not a.out:
            raise SystemExit(f"{a.results} is not the main results/ folder: its figures may not reach figures/. "
                             f"Give --out DIR, for example --out smoke/figures")
        bad = claims.inside_main_folder(a.out)
        if bad:
            raise SystemExit(f"--out {a.out} is a main folder or inside one ({', '.join(bad)}): "
                             f"test figures may not go there")
        if a.draft:
            raise SystemExit("--draft is for the main results/: test figures are marked SMOKE already")
        out, smoke, label, check = Path(a.out), "SMOKE", Path(a.results).as_posix(), "test"
    commit = git("rev-parse", "HEAD").stdout.strip() or "unknown"
    out.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(out / "MANIFEST.tsv")
    failed, tables = [], claims.load_tables(a.results)
    for name in a.only or FIGURES:
        d = Data(tables, a.seeds)
        try:
            files = FIGURES[name](d, out, smoke)
        except Missing as e:
            plt.close("all")
            failed.append(name)
            print(f"NOT DRAWN {name}: {e}")
            continue
        inputs = ";".join(f"{f}={sha256(Path(a.results) / Path(f).relative_to('results'))}" for f in sorted(d.used))
        for f in files:
            manifest[f.name] = dict(figure=f.name, sha256=sha256(f), inputs=inputs, git_commit=commit, results=label,
                                    check=check)
        print(f"drew {name} from {len(d.used)} CSV files{f' ({smoke})' if smoke else ''}")
    write_manifest(out / "MANIFEST.tsv", manifest)
    if failed:
        raise SystemExit(f"{len(failed)} figures not drawn: {failed}")


if __name__ == "__main__":
    main()
