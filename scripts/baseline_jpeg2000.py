"""Baselines V7 and V8.

  python scripts/baseline_jpeg2000.py encode   # JPEG2000 table, results/cache/j2k_{test,train2000}.npz
  python scripts/baseline_jpeg2000.py analyze  # results/V7.csv, results/V8.csv [--out results] [--replace]

analyze keeps existing CSV files. --replace moves them to <out>/archive/<UTC time>/ first.
--allow_dirty needs an --out other than results/ (and cannot run encode, which writes results/cache/).
"""
import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from jscc.common import ROOT, generator, git_commit
from jscc.data import load_cifar10
from jscc.digital import PAYLOAD_TARGETS, LEVELS, best_quality, capacity_bits, encode_image, fbl_bits, fbl_error, psnr_u8
from jscc.guards import archive, refuse_test_run, utc_stamp
from jscc.snr import pilot_error_db

CACHE = ROOT / "results" / "cache"
P_SET = (1e-1, 1e-2, 1e-3, 1e-4)
CS = (16, 8)
EVAL_BS = 500


def to_u8(x):
    return (x.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)


def encode(workers):
    CACHE.mkdir(parents=True, exist_ok=True)
    train = load_cifar10(ROOT / "data", train=True)
    mean_colour = train.mean(dim=(0, 2, 3)).numpy() * 255
    for split, x in (("train2000", train[:2000]), ("test", load_cifar10(ROOT / "data", train=False))):
        imgs = list(to_u8(x))
        with Pool(workers) as pool:
            out = pool.map(encode_image, imgs, chunksize=20)
        mean_psnr = np.array([psnr_u8(np.broadcast_to(mean_colour, im.shape).round(), im) for im in imgs])
        np.savez_compressed(CACHE / f"j2k_{split}.npz", size=np.stack([o[0] for o in out]),
                            quality=np.stack([o[1] for o in out]), mean_psnr=mean_psnr,
                            payload_targets=PAYLOAD_TARGETS, levels=np.array(LEVELS))
        print(f"{split}: {len(imgs)} images encoded", flush=True)


def load(split):
    d = np.load(CACHE / f"j2k_{split}.npz")
    return d["size"], d["quality"], d["mean_psnr"]


def fbl_psnr(table, k, snr_tx, snr_true, p_target):
    """Mean PSNR when the rate is set for snr_tx (scalar or [N]) with target p, and the channel is snr_true."""
    size, quality, mean_psnr = table
    bits = fbl_bits(k, snr_tx, p_target)
    q, ok = best_quality(size, quality, mean_psnr, bits)
    p_err = np.where(ok, fbl_error(k, snr_true, bits), 0.0)
    return float(np.mean((1 - p_err) * q + p_err * mean_psnr)), float(ok.mean()), float(np.mean(p_err))


def analyze(commit, out, replace=False):
    out = Path(out)
    kept = [str(out / f"{name}.csv") for name in ("V7", "V8") if (out / f"{name}.csv").exists()]
    if kept and not replace:
        raise SystemExit(f"{' and '.join(kept)} exist: --replace archives them and writes new ones")
    test, train = load("test"), load("train2000")
    n = len(test[2])
    v7, v8 = [], []
    p_star = {}
    for c in CS:
        k = 32 * c
        for s in np.arange(-5, 20 + 1e-9, 1.0):
            q, ok = best_quality(*test, capacity_bits(k, s))
            v7.append(dict(c=c, k=k, snr_db=s, scheme="capacity", p_target="", psnr=float(q.mean()),
                           frac_fit=float(ok.mean()), mean_block_error=0.0, n_images=n, git_commit=commit))
            train_psnr = {p: fbl_psnr(train, k, s, s, p)[0] for p in P_SET}
            best_p = max(P_SET, key=lambda p: train_psnr[p])
            p_star[(c, s)] = best_p
            for p in P_SET:
                mean, fit, err = fbl_psnr(test, k, s, s, p)
                v7.append(dict(c=c, k=k, snr_db=s, scheme="fbl_chosen" if p == best_p else "fbl", p_target=p,
                               psnr=mean, frac_fit=fit, mean_block_error=err, n_images=n, git_commit=commit))

        def p_for(snr_tx):
            return np.array([p_star[(c, float(np.clip(np.round(t), -5, 20)))] for t in np.atleast_1d(snr_tx)])

        for s in np.arange(0, 20 + 1e-9, 2.0):
            for e in (-4, -3, -2, -1, 0, 1, 2, 3, 4):
                mean, fit, err = fbl_psnr(test, k, s + e, s, p_for(s + e))
                v8.append(dict(c=c, k=k, snr_db=s, source=f"offset:{e:+g}", psnr=mean, frac_fit=fit,
                               mean_block_error=err, n_images=n, git_commit=commit))
            for n_p in (1, 2, 4, 8, 16, 32, 64):
                err_db = np.concatenate([
                    pilot_error_db(min(EVAL_BS, n - i), n_p, generator("pilot", n_p, round(float(s), 3), 0, b)).numpy()[:, 0]
                    for b, i in enumerate(range(0, n, EVAL_BS))])
                mean, fit, err = fbl_psnr(test, k, s + err_db, s, p_for(s + err_db))
                v8.append(dict(c=c, k=k, snr_db=s, source=f"pilot:{n_p}", psnr=mean, frac_fit=fit,
                               mean_block_error=err, n_images=n, git_commit=commit))
    out.mkdir(parents=True, exist_ok=True)
    stamp = utc_stamp()
    for name, rows in (("V7", v7), ("V8", v8)):
        target = out / f"{name}.csv"
        if target.exists():
            archive(target, out, stamp)
        with open(target, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {target} ({len(rows)} rows)")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["encode", "analyze"])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default=str(ROOT / "results"), help="analyze only")
    p.add_argument("--replace", action="store_true", help="analyze: archive existing CSV files and write new ones")
    p.add_argument("--allow_dirty", action="store_true")
    a = p.parse_args(argv)
    refuse_test_run(CACHE if a.step == "encode" else a.out, "results", ["--allow_dirty"] if a.allow_dirty else [])
    commit = git_commit(a.allow_dirty)
    encode(a.workers) if a.step == "encode" else analyze(commit, a.out, a.replace)


if __name__ == "__main__":
    main()
