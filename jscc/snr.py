"""SNR side information: what the attention modules are told."""
import math

import torch

CONST_SNR_DB = 10.0
TRAIN_SNR_DB = (0.0, 20.0)
ATTENTION_KINDS = ("const", "adj", "robust", "inst")


def pilot_error_db(n, n_pilots, generator):
    """Error (estimate minus true, dB) of the SNR estimated from n_pilots known pilots on AWGN.

    N * estimated noise power / noise power ~ Gamma(N, 1), drawn exactly as a sum of N exponentials.
    """
    u = torch.rand(n, n_pilots, generator=generator, dtype=torch.float64).clamp_min(1e-300)
    g = -u.log().sum(1, keepdim=True)
    return (-10 * torch.log10(g / n_pilots)).float()


def pilot_error_moments_db(n_pilots):
    """Exact mean and standard deviation of pilot_error_db."""
    from scipy.special import digamma, polygamma
    a = 10 / math.log(10)
    return a * (math.log(n_pilots) - digamma(n_pilots)), a * math.sqrt(polygamma(1, n_pilots))


def inst_snr_db(snr_db, h):
    return snr_db + 10 * torch.log10(h.pow(2).sum(-1).clamp_min(1e-12))


def energy_snr_db(y, P=1.0, floor=1e-4):
    """Decoder-side estimate from the received block: noise power = |y|^2 / k - P, since |x|^2 = kP.

    y: [B, 2k] reals. Returns the estimate [B, 1] and a mask of blocks where the floor applied.
    """
    k = y.size(1) / 2
    noise = y.pow(2).sum(1, keepdim=True) / k - P
    floored = noise < floor * P
    return 10 * torch.log10(P / noise.clamp_min(floor * P)), floored


def side_info(kind, snr_db, h=None):
    """SNR given to the attention modules when the SNR is known exactly, or None without attention."""
    if kind not in ATTENTION_KINDS:
        return None
    if kind == "const":
        return torch.full_like(snr_db, CONST_SNR_DB)
    if kind == "inst":
        return inst_snr_db(snr_db, h)
    return snr_db
