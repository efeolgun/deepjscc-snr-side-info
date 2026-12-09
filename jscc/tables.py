"""Read result CSV files into lists of dicts with numbers converted, and group them."""
import csv
from collections import defaultdict
from pathlib import Path


def _num(v):
    try:
        return float(v)
    except ValueError:
        return v


def read(path):
    path = Path(path)
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    rows = []
    for f in files:
        rows += [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(open(f))]
    return rows


def where(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def curve(rows, x="snr_db", y="psnr"):
    pts = sorted((r[x], r[y]) for r in rows)
    return [p[0] for p in pts], [p[1] for p in pts]


def by_seed(rows, x="snr_db", y="psnr"):
    out = defaultdict(dict)
    for r in rows:
        out[int(r["seed"])][r[x]] = r[y]
    return dict(out)
