"""The 64 training runs and the models and SNR grids of each evaluation."""

FIXED_SNRS = (1, 7, 13, 19)
SEEDS = (0, 1, 2)
FIXED_SEEDS = (0, 1)
CS = (16, 8)
TRAIN = dict(epochs=100, lr=1e-3, lr_drop=75, bs=64, pilots=4, clip=1.0)
PILOTS = (1, 2, 4, 8, 16, 32, 64)
OFFSETS = (-4, -3, -2, -1, 1, 2, 3, 4)


def grid(start, stop, step):
    return [float(s) for s in range(start, stop + 1, step)]


SUITE_SNRS = {"V1": grid(-5, 20, 1), "V2": grid(0, 20, 2), "V3": grid(0, 20, 2), "V45": grid(-4, 20, 2),
              "V6": grid(0, 20, 2)}


def run_name(channel, c, kind, seed, snr=None):
    return f"{channel}_c{c}_{kind}{'' if snr is None else int(snr)}_s{seed}"


def all_runs():
    """Queue order follows the cut order: core runs of all seeds first,
    then the fixed models of seed 0, then inst, then the fixed models of seed 1."""
    core, inst, fixed = [], [], []
    for seed in SEEDS:
        for c in CS:
            core += [dict(channel="awgn", c=c, kind=k, seed=seed, snr=None) for k in ("blind", "const", "adj", "robust")]
            core += [dict(channel="rayleigh", c=c, kind=k, seed=seed, snr=None) for k in ("blind", "const", "adj")]
            inst.append(dict(channel="rayleigh", c=c, kind="inst", seed=seed, snr=None))
            if seed in FIXED_SEEDS:
                fixed += [dict(channel="awgn", c=c, kind="fixed", seed=seed, snr=s) for s in FIXED_SNRS]
    runs = core + [r for r in fixed if r["seed"] == 0] + inst + [r for r in fixed if r["seed"] != 0]
    for r in runs:
        r["name"] = run_name(r["channel"], r["c"], r["kind"], r["seed"], r["snr"])
    return runs


def in_suite(suite, channel, kind, seed):
    """The models each evaluation uses."""
    if suite == "V1":
        return True
    if suite == "V2":
        return kind in (("adj", "robust") if channel == "awgn" else ("adj", "inst"))
    if suite == "V3":
        return channel == "awgn" and kind in ("adj", "robust")
    if suite == "V45":
        return channel == "awgn" and seed == 0
    if suite == "V6":
        return channel == "awgn" and kind in ("const", "adj", "robust")
    raise ValueError(suite)


def suite_runs(suite):
    return [r["name"] for r in all_runs() if in_suite(suite, r["channel"], r["kind"], r["seed"])]
