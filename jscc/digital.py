"""Separation baselines: JPEG2000 encodings and the channel-code rate models."""
import io

import numpy as np
from PIL import Image
from scipy.stats import norm

PAYLOAD_TARGETS = np.geomspace(8, 2000, 150)
LEVELS = (2, 3, 4)
TILE_OVERHEAD = 16
LOG2E = np.log2(np.e)


def psnr_u8(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2) / 255.0 ** 2
    return 10 * np.log10(1.0 / max(mse, 1e-10))


def _encode(im, rate, levels):
    buf = io.BytesIO()
    im.save(buf, format="JPEG2000", no_jp2=True, irreversible=True, mct=1, quality_mode="rates",
            quality_layers=[float(rate)], num_resolutions=levels)
    data = buf.getvalue()
    sot = data.find(b"\xff\x90")
    if sot < 0 or data[sot + 12:sot + 14] != b"\xff\x93" or not data.endswith(b"\xff\xd9"):
        raise ValueError("unexpected codestream layout")
    return data, sot


def encode_image(img_u8):
    """Payload bytes and PSNR for every payload target and resolution level.

    Payload: the bytes after the SOD marker, without the final EOC marker. The main header and the
    16 bytes of tile-part header and end marker are fixed by the settings, so the receiver knows them.
    The rate of OpenJPEG counts the whole codestream, so each target is turned into a rate.
    """
    im = Image.fromarray(img_u8)
    raw = img_u8.size
    size, quality = [], []
    for levels in LEVELS:
        _, header = _encode(im, 10.0, levels)
        for target in PAYLOAD_TARGETS:
            data, sot = _encode(im, raw / (header + TILE_OVERHEAD + target), levels)
            if sot != header:
                raise ValueError("main header length changed with the rate")
            dec = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
            size.append(len(data) - sot - TILE_OVERHEAD)
            quality.append(psnr_u8(dec, img_u8))
    return np.array(size, dtype=np.int32), np.array(quality, dtype=np.float32)


def capacity_bits(k, snr_db):
    return k * np.log2(1 + 10 ** (np.asarray(snr_db) / 10))


def dispersion(snr_db):
    s = 10 ** (np.asarray(snr_db) / 10)
    return s * (s + 2) / (s + 1) ** 2 * LOG2E ** 2


def fbl_bits(k, snr_db, p):
    """Normal approximation: log2 M = kC - sqrt(kV) Qinv(p) + 0.5 log2 k, at least 0."""
    bits = capacity_bits(k, snr_db) - np.sqrt(k * dispersion(snr_db)) * norm.isf(p) + 0.5 * np.log2(k)
    return np.maximum(bits, 0.0)


def fbl_error(k, snr_db, bits):
    """Block error probability of a rate-log2(M) code at the true SNR, by the same approximation."""
    return norm.sf((capacity_bits(k, snr_db) - bits + 0.5 * np.log2(k)) / np.sqrt(k * dispersion(snr_db)))


def best_quality(size, quality, mean_psnr, bits):
    """Per image: max(best encoding of at most `bits` bits, mean-colour PSNR) if one fits, else the mean-colour PSNR.

    size, quality: [N, E]. bits: scalar or [N]. Returns PSNR [N] and the mask of images that fit.
    """
    fits = size * 8 <= np.reshape(bits, (-1, 1))
    best = np.where(fits, quality, -np.inf).max(1)
    ok = fits.any(1)
    return np.where(ok, np.maximum(best, mean_psnr), mean_psnr), ok
