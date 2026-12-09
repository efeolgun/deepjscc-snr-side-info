"""One evaluation pass: a model, a true SNR and an SNR source for each side, with paired noise.

An SNR source is one of: ("true",), ("offset", eps_db), ("pilot", N), ("energy",), ("quant1",).
"quant1" adds u ~ U(-0.5, 0.5) dB per image: the error of an SNR quantized to 1 dB steps.
Noise, fades and pilot errors come from CPU generators keyed by (stream, SNR, draw, batch), so every
model with the same k sees the same draws on the same images.
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch

from .common import file_sha, generator
from .metrics import lpips, psnr, ssim
from .model import DeepJSCC
from .snr import ATTENTION_KINDS, TRAIN_SNR_DB, energy_snr_db, pilot_error_db, side_info


@dataclass
class Loaded:
    name: str
    model: DeepJSCC
    kind: str
    channel: str
    c: int
    seed: int
    sha: str


def load_run(run_dir, dev):
    run_dir = Path(run_dir)
    done = json.loads((run_dir / "done.json").read_text())
    ck = torch.load(run_dir / "model.pt", map_location=dev)
    a = ck["args"]
    model = DeepJSCC(a["c"], a["channel"], attention=a["kind"] in ATTENTION_KINDS).to(dev)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    sha = file_sha(run_dir / "model.pt")
    if sha != done["model_sha"]:
        raise SystemExit(f"{run_dir}: model.pt does not match done.json")
    return Loaded(a["name"], model, a["kind"], a["channel"], a["c"], a["seed"], sha)


def _source_side(source, base, y, pilot_err, quant_err):
    """SNR given to one side. base: what this model gets with the true SNR."""
    if base is None:
        return None, None
    tag = source[0]
    if tag == "true":
        return base, None
    if tag == "offset":
        return base + source[1], None
    if tag == "pilot":
        return base + pilot_err, None
    if tag == "quant1":
        return base + quant_err, None
    if tag == "energy":
        est, floored = energy_snr_db(y)
        return est, floored
    raise ValueError(f"unknown SNR source {source}")


@torch.no_grad()
def run_pass(m, images, snr_db, enc=("true",), dec=("true",), draws=1, bs=500, power_tile=None,
             with_lpips=False, factors=False):
    """images: CPU tensor [N, 3, H, W] or a list of single images. Returns a dict of results."""
    dev = next(m.model.parameters()).device
    batch_list = [images[i:i + bs] for i in range(0, len(images), bs)] if torch.is_tensor(images) else images
    if m.kind not in ATTENTION_KINDS and (enc[0] != "true" or dec[0] != "true"):
        raise ValueError("a model without attention has no SNR input to perturb")
    pilots = {s[1] for s in (enc, dec) if s[0] == "pilot"}
    if len(pilots) > 1:
        raise ValueError("both sides must use the same pilot estimate")
    n_pilots = next(iter(pilots)) if pilots else None
    if enc[0] == "energy":
        raise ValueError("the encoder cannot use the energy of the block it has not sent yet")
    if m.channel != "awgn" and (pilots or dec[0] == "energy"):
        raise ValueError("pilot and energy estimates are defined for AWGN only")

    ps, ss, lp, side_out, floor_hits, fac, per_draw = [], [], [], [], [], [], []
    for d in range(draws):
        n_before = len(ps)
        for b, x in enumerate(batch_list):
            x = x.to(dev)
            B, k = x.size(0), m.c * x.size(2) * x.size(3) // 32
            g = generator("noise", round(float(snr_db), 3), d, b)
            snr = torch.full((B, 1), float(snr_db), device=dev)
            h = (torch.randn(B, 1, 2, generator=g) / math.sqrt(2)).to(dev) if m.channel == "rayleigh" else None
            noise = torch.randn(B, k, 2, generator=g).to(dev)
            pilot_err = None
            if n_pilots:
                pilot_err = pilot_error_db(B, n_pilots, generator("pilot", n_pilots, round(float(snr_db), 3), d, b)).to(dev)
            quant_err = None
            if "quant1" in (enc[0], dec[0]):
                key = ("quant1", round(float(snr_db), 3), d, b)
                quant_err = (torch.rand(B, 1, generator=generator(*key)) - 0.5).to(dev)
            base = side_info(m.kind, snr, h)
            s_enc, _ = _source_side(enc, base, None, pilot_err, quant_err)
            z = m.model.encode(x, s_enc, power_tile)
            y = m.model.channel(z.flatten(1), snr, h, noise)
            s_dec, floored = _source_side(dec, base, y, pilot_err, quant_err)
            out = m.model.decode(y.view(z.shape), s_dec)
            if factors:
                fac.append([f.cpu() for f in m.model.attention_factors()])
            ps.append(psnr(out, x).cpu())
            ss.append(ssim(out, x).cpu())
            if with_lpips:
                lp.append(lpips(out, x).cpu())
            for s in (s_enc, s_dec):
                if s is not None:
                    side_out.append(((s < TRAIN_SNR_DB[0]) | (s > TRAIN_SNR_DB[1])).float().flatten().cpu())
            if floored is not None:
                floor_hits.append(floored.float().flatten().cpu())
        per_draw.append(torch.cat(ps[n_before:]).mean().item())

    p = torch.cat(ps)
    res = {"psnr": p.mean().item(), "psnr_sd": p.std().item(), "ssim": torch.cat(ss).mean().item(),
           "n_values": p.numel(), "draws": draws, "psnr_by_draw": ";".join(f"{v:.6f}" for v in per_draw),
           "frac_side_outside_train_range": torch.cat(side_out).mean().item() if side_out else "",
           "frac_energy_floor": torch.cat(floor_hits).mean().item() if floor_hits else ""}
    if with_lpips:
        res["lpips"] = torch.cat(lp).mean().item()
    if factors:
        res["factors"] = [torch.cat([f[i] for f in fac]).mean(0) for i in range(len(fac[0]))]
    return res
