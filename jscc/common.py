"""Paths, device, git state, file hashes and seeds shared by the scripts."""
import hashlib
import subprocess
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def git_commit(allow_dirty=False):
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    if dirty and not allow_dirty:
        raise SystemExit("tracked files have uncommitted changes: commit first, or pass --allow_dirty")
    return commit + ("-dirty" if dirty else "")


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def stream_seed(*key):
    """A 63-bit seed that depends only on the key, e.g. ("noise", snr, draw, batch)."""
    return int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], "big") >> 1


def generator(*key):
    return torch.Generator().manual_seed(stream_seed(*key))
