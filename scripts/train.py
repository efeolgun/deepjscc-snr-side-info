"""Train one model. Writes runs/<name>/{args.json, log.csv, model.pt, done.json}.

Into the main runs/ only with the values of TRAIN and a clean tree. Test runs go elsewhere, e.g. --out smoke/runs.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from jscc.common import ROOT, device, file_sha, generator, git_commit
from jscc.data import batches, load_cifar10
from jscc.experiments import TRAIN, run_name
from jscc.guards import refuse_test_run
from jscc.metrics import psnr
from jscc.model import DeepJSCC
from jscc.snr import ATTENTION_KINDS, TRAIN_SNR_DB, pilot_error_db, side_info
from scripts.run_queue import alive

MONITOR_IMAGES = 2000
MONITOR_SNR_DB = 10.0


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--channel", choices=["awgn", "rayleigh"], required=True)
    p.add_argument("--c", type=int, required=True)
    p.add_argument("--kind", choices=["fixed", "blind", *ATTENTION_KINDS], required=True)
    p.add_argument("--snr", type=float, default=None, help="training SNR of a fixed model")
    p.add_argument("--seed", type=int, required=True)
    for key, value in TRAIN.items():
        p.add_argument(f"--{key}", type=type(value), default=value)
    p.add_argument("--out", default=str(ROOT / "runs"))
    p.add_argument("--allow_dirty", action="store_true")
    a = p.parse_args(argv)
    if (a.kind == "fixed") != (a.snr is not None):
        p.error("--snr is required for kind fixed and only for it")
    if a.kind == "robust" and a.channel != "awgn":
        p.error("the pilot model is defined for AWGN only")
    if a.kind == "inst" and a.channel != "rayleigh":
        p.error("kind inst needs a Rayleigh channel")
    a.name = run_name(a.channel, a.c, a.kind, a.seed, a.snr)
    flags = ["--allow_dirty"] if a.allow_dirty else []
    refuse_test_run(a.out, "runs", flags + [f"--{k}" for k, v in TRAIN.items() if getattr(a, k) != v])
    return a


def train_side(a, snr, h, g_pilot):
    side = side_info(a.kind, snr, h)
    if a.kind == "robust":
        side = side + pilot_error_db(snr.size(0), a.pilots, g_pilot).to(snr.device)
    return side


def monitor(model, a, x, dev):
    model.eval()
    g = generator("monitor")
    with torch.no_grad():
        snr = torch.full((x.size(0), 1), MONITOR_SNR_DB, device=dev)
        h = (torch.randn(x.size(0), 1, 2, generator=g) / math.sqrt(2)).to(dev) if a.channel == "rayleigh" else None
        k = a.c * x.size(2) * x.size(3) // 32
        noise = torch.randn(x.size(0), k, 2, generator=g).to(dev)
        out = model(x, snr, side_info(a.kind, snr, h), h=h, noise=noise)
    model.train()
    return psnr(out, x).mean().item()


def main(argv=None):
    a = get_args(argv)
    commit = git_commit(a.allow_dirty)
    dev = device()
    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    if alive(out):
        raise SystemExit(f"{out}: process {(out / 'running.pid').read_text()} is training this run already")
    (out / "done.json").unlink(missing_ok=True)
    pid_file = out / "running.pid"
    pid_file.write_text(str(os.getpid()))

    torch.manual_seed(a.seed)
    model = DeepJSCC(a.c, a.channel, attention=a.kind in ATTENTION_KINDS).to(dev)
    g_data = torch.Generator().manual_seed(a.seed)
    g_pilot = generator("train-pilot", a.seed)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    n_params = sum(p.numel() for p in model.parameters())

    info = {**vars(a), "git_commit": commit, "device": str(dev), "torch": str(torch.__version__),
            "n_params": n_params, "started": datetime.now().isoformat(timespec="seconds")}
    (out / "args.json").write_text(json.dumps(info, indent=2))

    x_train = load_cifar10(ROOT / "data", train=True)
    x_monitor = x_train[:MONITOR_IMAGES].to(dev)
    x_train = x_train.to(dev)
    clip = a.clip if a.clip > 0 else math.inf

    rows = []
    for epoch in range(1, a.epochs + 1):
        if epoch == a.lr_drop:
            for group in opt.param_groups:
                group["lr"] = a.lr / 10
        t0 = time.time()
        loss_sum, n, norms = 0.0, 0, []
        for xb in batches(x_train, a.bs, shuffle=True, generator=g_data):
            B = xb.size(0)
            if a.kind == "fixed":
                snr = torch.full((B, 1), a.snr, device=dev)
            else:
                snr = torch.empty(B, 1, device=dev).uniform_(*TRAIN_SNR_DB)
            h = model.channel.draw_h(B, dev) if a.channel == "rayleigh" else None
            loss = (model(xb, snr, train_side(a, snr, h, g_pilot), h=h) - xb).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), clip))
            opt.step()
            loss_sum += loss.detach() * B
            n += B
        train_mse = (loss_sum / n).item()
        norms = torch.stack(norms).cpu()
        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_mse": train_mse,
               "monitor_psnr_db": monitor(model, a, x_monitor, dev),
               "grad_norm_median": norms.median().item(), "grad_norm_max": norms.max().item(),
               "frac_clipped": (norms > clip).float().mean().item(), "epoch_time_s": time.time() - t0}
        rows.append(row)
        print(" ".join(f"{k} {v:.5g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
        with open(out / "log.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(rows)
        if not math.isfinite(train_mse) or not torch.isfinite(norms).all():
            pid_file.unlink(missing_ok=True)
            raise SystemExit(f"{a.name}: non-finite loss or gradient in epoch {epoch}")

    torch.save({"state_dict": model.state_dict(), "args": info, "epoch": a.epochs}, out / "model.pt")
    done = {"epochs": a.epochs, "final_train_mse": rows[-1]["train_mse"],
            "final_monitor_psnr_db": rows[-1]["monitor_psnr_db"], "model_sha": file_sha(out / "model.pt"),
            "git_commit": commit, "finished": datetime.now().isoformat(timespec="seconds")}
    (out / "done.json").write_text(json.dumps(done, indent=2))
    pid_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
