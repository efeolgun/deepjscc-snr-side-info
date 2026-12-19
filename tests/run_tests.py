"""Plain-assert tests. Run: python tests/run_tests.py"""
import importlib.util
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from jscc import digital, evaluation, snr as snrlib
from jscc.common import generator
from jscc.experiments import all_runs
from jscc.metrics import psnr, ssim
from jscc.model import Channel, DeepJSCC, PowerNormalization

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def close(a, b, tol):
    assert abs(a - b) <= tol, f"{a} vs {b} (tol {tol})"


@test
def power_per_image_and_tile():
    torch.manual_seed(0)
    z = torch.randn(4, 16, 8, 8) * 3
    k = 16 * 8 * 8 / 2
    zn = PowerNormalization(1.0)(z)
    for e in zn.pow(2).flatten(1).sum(1):
        close(e.item() / k, 1.0, 1e-4)
    z = torch.randn(2, 16, 192, 128) * torch.linspace(0.1, 5, 128)
    zt = PowerNormalization(1.0)(z, tile=8)
    tiles = zt.view(2, 16, 24, 8, 16, 8).pow(2).sum(dim=(1, 3, 5))
    assert torch.allclose(tiles / (16 * 64 / 2), torch.ones_like(tiles), atol=1e-4)
    close(zt.pow(2).flatten(1).sum(1)[0].item() / (16 * 192 * 128 / 2), 1.0, 1e-4)


@test
def awgn_noise_power():
    torch.manual_seed(0)
    ch = Channel("awgn")
    x = torch.zeros(1000, 2048)
    for s in (0.0, 10.0, -5.0):
        y = ch(x, torch.full((1000, 1), s))
        measured = y.view(1000, -1, 2).pow(2).sum(-1).mean().item()
        close(measured / 10 ** (-s / 10), 1.0, 0.01)


@test
def rayleigh_mean_snr():
    torch.manual_seed(0)
    ch = Channel("rayleigh")
    h = ch.draw_h(200000, "cpu")
    close(h.pow(2).sum(-1).mean().item(), 1.0, 0.01)
    x = PowerNormalization()(torch.randn(20000, 8, 4, 4)).flatten(1)
    h = ch.draw_h(20000, "cpu")
    hx = ch(x, torch.full((20000, 1), 300.0), h)
    close(hx.pow(2).sum(1).mean().item() / (x.size(1) / 2), 1.0, 0.03)


@test
def pilot_error_distribution():
    table = {1: (2.507, 5.570), 2: (1.174, 3.488), 4: (0.565, 2.314), 8: (0.277, 1.585),
             16: (0.137, 1.103), 32: (0.068, 0.774), 64: (0.034, 0.545)}
    for n, (mean, sd) in table.items():
        m, s = snrlib.pilot_error_moments_db(n)
        close(m, mean, 6e-4)
        close(s, sd, 6e-4)
        e = snrlib.pilot_error_db(400000, n, torch.Generator().manual_seed(n))
        close(e.mean().item(), m, 4 * s / math.sqrt(400000) + 1e-3)
        close(e.std().item(), s, 0.01 * s)


@test
def energy_estimate():
    torch.manual_seed(0)
    ch = Channel("awgn")
    for s, k in ((0.0, 512), (10.0, 512), (10.0, 256)):
        x = PowerNormalization()(torch.randn(20000, k * 2 // 64, 8, 8)).flatten(1)
        y = ch(x, torch.full((20000, 1), s))
        est, floored = snrlib.energy_snr_db(y)
        rel = (10 ** (-est / 10) - 10 ** (-s / 10)) / 10 ** (-s / 10)
        close(rel[~floored].std().item(), math.sqrt(1 + 2 * 10 ** (s / 10)) / math.sqrt(k), 0.03)


@test
def side_information_by_kind():
    s = torch.tensor([[3.0], [17.0]])
    h = torch.tensor([[[1.0, 1.0]], [[0.1, 0.0]]])
    assert snrlib.side_info("fixed", s) is None and snrlib.side_info("blind", s) is None
    assert torch.equal(snrlib.side_info("const", s), torch.full_like(s, 10.0))
    assert torch.equal(snrlib.side_info("adj", s), s) and torch.equal(snrlib.side_info("robust", s), s)
    inst = snrlib.side_info("inst", s, h)
    close(inst[0, 0].item(), 3 + 10 * math.log10(2), 1e-5)
    close(inst[1, 0].item(), 17 - 20, 1e-4)


@test
def shapes_and_bandwidth():
    for c in (16, 8):
        m = DeepJSCC(c, "awgn", attention=True)
        z = m.encode(torch.rand(2, 3, 32, 32), torch.zeros(2, 1))
        assert z.numel() // 2 / 2 == 32 * c and (z.numel() // 2 / 2) / (3 * 32 * 32) == c / 96
        out = m(torch.rand(1, 3, 512, 768), torch.zeros(1, 1), torch.zeros(1, 1), power_tile=8)
        assert out.shape == (1, 3, 512, 768)


@test
def gradients_reach_every_parameter():
    torch.manual_seed(0)
    for channel, att in (("awgn", True), ("awgn", False), ("rayleigh", True)):
        m = DeepJSCC(8, channel, attention=att)
        x = torch.rand(8, 3, 32, 32)
        s = torch.rand(8, 1) * 20
        h = m.channel.draw_h(8, "cpu") if channel == "rayleigh" else None
        (m(x, s, s if att else None, h=h) - x).pow(2).mean().backward()
        for name, p in m.named_parameters():
            assert p.grad is not None and p.grad.abs().sum() > 0, name


@test
def metrics_sanity():
    x = torch.rand(4, 3, 32, 32)
    close(psnr(x, x).min().item(), 100.0, 1e-4)
    close(ssim(x, x).min().item(), 1.0, 1e-5)
    close(psnr(torch.zeros(1, 3, 8, 8), torch.full((1, 3, 8, 8), 0.1)).item(), 20.0, 1e-4)


@test
def experiment_list():
    runs = all_runs()
    names = [r["name"] for r in runs]
    assert len(runs) == 64 and len(set(names)) == 64
    count = lambda **kw: sum(all(r[k] == v for k, v in kw.items()) for r in runs)
    assert count(kind="fixed") == 16 and count(channel="rayleigh") == 24 and count(kind="const") == 12
    assert count(kind="robust", channel="awgn") == 6 and count(kind="inst", channel="rayleigh") == 6
    kinds = [(r["kind"], r["seed"]) for r in runs]
    assert all(k[0] not in ("fixed", "inst") for k in kinds[:42])
    assert all(k == ("fixed", 0) for k in kinds[42:50]) and all(k[0] == "inst" for k in kinds[50:56])
    assert all(k == ("fixed", 1) for k in kinds[56:])


@test
def queue_helpers():
    spec = importlib.util.spec_from_file_location("queue_script", ROOT / "scripts" / "run_queue.py")
    q = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(q)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        assert not q.finished(d, 100) and not q.alive(d)
        (d / "done.json").write_text('{"epochs": 2}')
        assert q.finished(d, 2) and not q.finished(d, 100)
        (d / "running.pid").write_text(str(__import__("os").getpid()))
        assert q.alive(d)
        (d / "running.pid").write_text("999999")
        assert not q.alive(d)


@test
def jpeg2000_payload_accounting():
    img = (torch.rand(32, 32, 3, generator=torch.Generator().manual_seed(0)) * 255).round().byte().numpy()
    size, quality = digital.encode_image(img)
    n = len(digital.PAYLOAD_TARGETS)
    assert size.shape == quality.shape == (n * len(digital.LEVELS),)
    from PIL import Image
    data, sot = digital._encode(Image.fromarray(img), 10.0, 3)
    assert data[sot + 12:sot + 14] == b"\xff\x93" and data[-2:] == b"\xff\xd9"
    assert size.min() > 0 and size.max() > 1000 and np.isfinite(quality).all()


def _loaded(kind, channel="awgn", c=8, seed=0):
    torch.manual_seed(seed)
    m = DeepJSCC(c, channel, attention=kind in snrlib.ATTENTION_KINDS).eval()
    return evaluation.Loaded(kind, m, kind, channel, c, seed, "test")


def _record(m):
    seen = {}
    enc, dec, ch = m.model.encode, m.model.decode, m.model.channel.forward
    m.model.encode = lambda x, side=None, tile=None: (seen.__setitem__("enc", side), enc(x, side, tile))[1]
    m.model.decode = lambda y, side=None: (seen.__setitem__("dec", side), dec(y, side))[1]
    m.model.channel.forward = lambda x, s, h=None, noise=None: (seen.__setitem__("noise", noise), seen.__setitem__("h", h), ch(x, s, h, noise))[2]
    return seen


@test
def paired_noise_and_sources():
    x = torch.rand(40, 3, 32, 32)
    a, b = _loaded("adj"), _loaded("const", seed=1)
    ra, rb = _record(a), _record(b)
    evaluation.run_pass(a, x, 6.0, bs=40)
    evaluation.run_pass(b, x, 6.0, bs=40)
    assert torch.equal(ra["noise"], rb["noise"])
    close(rb["enc"].unique().item(), 10.0, 0)
    first = evaluation.run_pass(a, x, 6.0, bs=40)["psnr"]
    assert evaluation.run_pass(a, x, 6.0, bs=40)["psnr"] == first
    evaluation.run_pass(a, x, 6.0, ("offset", 2.0), ("true",), bs=40)
    assert torch.allclose(ra["enc"], torch.full((40, 1), 8.0)) and torch.allclose(ra["dec"], torch.full((40, 1), 6.0))
    evaluation.run_pass(a, x, 6.0, ("true",), ("offset", -3.0), bs=40)
    assert torch.allclose(ra["enc"], torch.full((40, 1), 6.0)) and torch.allclose(ra["dec"], torch.full((40, 1), 3.0))
    evaluation.run_pass(a, x, 6.0, ("pilot", 4), ("pilot", 4), bs=40)
    assert torch.equal(ra["enc"], ra["dec"]) and ra["enc"].std() > 0.5
    e1 = ra["enc"].clone()
    evaluation.run_pass(b, x, 6.0, bs=40)
    evaluation.run_pass(a, x, 6.0, ("pilot", 4), ("energy",), bs=40)
    assert torch.equal(ra["enc"], e1) and (ra["dec"] - 6.0).abs().mean() < 1.0
    evaluation.run_pass(a, x, 6.0, ("quant1",), ("quant1",), bs=40)
    q = ra["enc"] - 6.0
    assert torch.equal(ra["enc"], ra["dec"]) and q.abs().max() <= 0.5 and q.std() > 0.2
    r1, r2 = _loaded("adj", "rayleigh"), _loaded("inst", "rayleigh", seed=2)
    s1, s2 = _record(r1), _record(r2)
    evaluation.run_pass(r1, x, 6.0, bs=40)
    evaluation.run_pass(r2, x, 6.0, bs=40)
    assert torch.equal(s1["h"], s2["h"]) and torch.equal(s1["noise"], s2["noise"])
    assert torch.allclose(s2["enc"], snrlib.inst_snr_db(torch.full((40, 1), 6.0), s2["h"]))
    for bad in ((("energy",), ("true",)),):
        try:
            evaluation.run_pass(a, x, 6.0, *bad, bs=40)
            raise AssertionError("energy at the encoder was accepted")
        except ValueError:
            pass


@test
def normal_approximation():
    k = 512
    for s, ratio in ((0.0, 0.838), (10.0, 0.946), (20.0, 0.972)):
        bits = digital.fbl_bits(k, s, 1e-3)
        close(float(bits / digital.capacity_bits(k, s)), ratio, 6e-4)
        close(float(digital.fbl_error(k, s, bits)), 1e-3, 1e-9)
    close(float(digital.dispersion(60.0)), digital.LOG2E ** 2, 1e-5)


@test
def best_quality_picks_largest_fitting():
    size = np.array([[10, 20, 30], [50, 60, 70]])
    quality = np.array([[20.0, 25.0, 30.0], [31.0, 32.0, 33.0]], dtype=np.float32)
    q, ok = digital.best_quality(size, quality, np.array([5.0, 6.0]), 8 * 25)
    assert q.tolist() == [25.0, 6.0] and ok.tolist() == [True, False]


@test
def best_quality_never_below_mean_colour_when_it_fits():
    size = np.array([[10, 90]])
    quality = np.array([[11.0, 30.0]], dtype=np.float32)
    q, ok = digital.best_quality(size, quality, np.array([12.5]), 8 * 25)
    assert q.tolist() == [12.5] and ok.tolist() == [True]


@test
def training_never_loads_the_test_set():
    src = (ROOT / "scripts" / "train.py").read_text()
    assert "train=False" not in src and not re.search(r"test_batch|load_kodak", src)
    spec = importlib.util.spec_from_file_location("train_script", ROOT / "scripts" / "train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    calls = []

    def fake_load(root, train=True):
        calls.append(train)
        return torch.rand(128, 3, 32, 32, generator=torch.Generator().manual_seed(0))

    train.load_cifar10 = fake_load
    train.MONITOR_IMAGES = 32
    train.device = lambda: torch.device("cpu")
    with tempfile.TemporaryDirectory() as tmp:
        for argv in (["--channel", "awgn", "--kind", "fixed", "--snr", "7"], ["--channel", "awgn", "--kind", "blind"],
                     ["--channel", "awgn", "--kind", "const"], ["--channel", "awgn", "--kind", "robust"],
                     ["--channel", "rayleigh", "--kind", "adj"], ["--channel", "rayleigh", "--kind", "inst"]):
            train.main(argv + ["--c", "8", "--seed", "0", "--epochs", "2", "--lr_drop", "2", "--out", tmp, "--allow_dirty"])
        assert calls and all(calls), calls
        done = list(Path(tmp).glob("*/done.json"))
        assert len(done) == 6, done
        m = evaluation.load_run(Path(tmp) / "awgn_c8_robust_s0", torch.device("cpu"))
        assert m.kind == "robust" and m.model.attention


@test
def robust_training_side_is_noisy():
    spec = importlib.util.spec_from_file_location("train_script2", ROOT / "scripts" / "train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    a = train.get_args(["--channel", "awgn", "--c", "8", "--kind", "robust", "--seed", "0"])
    s = torch.full((100000, 1), 10.0)
    side = train.train_side(a, s, None, torch.Generator().manual_seed(0))
    m, sd = snrlib.pilot_error_moments_db(4)
    close((side - s).mean().item(), m, 0.03)
    close((side - s).std().item(), sd, 0.03)


def _script(name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _checkout(tmp):
    """A folder that looks like a checkout of this repository, so its runs/ and results/ count as main."""
    (Path(tmp) / "jscc").mkdir(parents=True, exist_ok=True)
    (Path(tmp) / "jscc" / "experiments.py").write_text("")
    return Path(tmp)


def _refused(fn, *words):
    try:
        fn()
    except SystemExit as e:
        assert all(w in str(e) for w in words), e
        return
    raise AssertionError(f"not refused: {words}")


def _fake_cifar(root, train=True):
    return torch.rand(128, 3, 32, 32, generator=torch.Generator().manual_seed(0))


def _tiny_run(out):
    train = _script("train")
    train.load_cifar10, train.MONITOR_IMAGES, train.device = _fake_cifar, 32, lambda: torch.device("cpu")
    train.main(["--channel", "awgn", "--c", "8", "--kind", "adj", "--seed", "0", "--epochs", "1", "--lr_drop", "1",
                "--out", str(out), "--allow_dirty"])
    return Path(out) / "awgn_c8_adj_s0"


@test
def evaluation_is_write_once():
    ev = _script("evaluate")
    ev.load_cifar10, ev.device = _fake_cifar, lambda: torch.device("cpu")
    with tempfile.TemporaryDirectory() as tmp:
        run = _tiny_run(Path(tmp) / "smoke_runs")
        argv = ["V1", "--runs_dir", str(run.parent), "--out", f"{tmp}/res", "--n_images", "8", "--allow_dirty"]
        ev.main(argv)
        target = Path(tmp) / "res" / "V1" / "awgn_c8_adj_s0.csv"
        first = target.read_bytes()
        target.write_text("old")
        ev.main(argv)
        assert target.read_text() == "old"
        ev.main(argv + ["--replace"])
        moved = list((Path(tmp) / "res" / "archive").glob("*/V1/awgn_c8_adj_s0.csv"))
        assert len(moved) == 1 and moved[0].read_text() == "old" and target.read_bytes() == first


@test
def test_runs_stay_out_of_main_folders():
    ev, train, bl = _script("evaluate"), _script("train"), _script("baseline_jpeg2000")
    ev.load_cifar10, ev.device, ev.git_commit = _fake_cifar, lambda: torch.device("cpu"), lambda allow_dirty=False: "x"
    with tempfile.TemporaryDirectory() as tmp:
        ck = _checkout(Path(tmp) / "repo")
        base = ["--channel", "awgn", "--c", "8", "--kind", "adj", "--seed", "0", "--out", str(ck / "runs")]
        assert train.get_args(base).epochs == 100
        _refused(lambda: train.get_args(base + ["--epochs", "2"]), "--epochs")
        _refused(lambda: train.get_args(base + ["--clip", "0"]), "--clip")
        _refused(lambda: train.get_args(base + ["--allow_dirty"]), "--allow_dirty")
        _refused(lambda: train.get_args(base[:-1] + [str(ck / "runs" / "sub")] + ["--allow_dirty"]), "--allow_dirty")
        run = _tiny_run(Path(tmp) / "smoke_runs")
        main_res = ["V1", "--out", str(ck / "results")]
        _refused(lambda: ev.main(main_res + ["--runs_dir", str(ck / "runs"), "--n_images", "8"]), "--n_images")
        _refused(lambda: ev.main(main_res + ["--runs_dir", str(ck / "runs"), "--allow_dirty"]), "--allow_dirty")
        _refused(lambda: ev.main(main_res + ["--runs_dir", str(ck / "runs"), "--rayleigh_draws", "1"]), "--rayleigh_draws")
        _refused(lambda: ev.main(main_res + ["--runs_dir", str(run.parent)]), "--runs_dir")
        shutil.copytree(run, ck / "runs" / run.name)
        _refused(lambda: ev.main(main_res + ["--runs_dir", str(ck / "runs"), "--rayleigh_draws", "5"]),
                 "differ from TRAIN", "epochs")
        assert not list((ck / "results").glob("V1/*.csv"))
        bl.git_commit = lambda allow_dirty=False: "x"
        bl.encode = bl.analyze = lambda *a: (_ for _ in ()).throw(AssertionError("baseline ran"))
        _refused(lambda: bl.main(["analyze", "--out", str(ck / "results"), "--allow_dirty"]), "--allow_dirty")
        _refused(lambda: bl.main(["encode", "--allow_dirty"]), "--allow_dirty")


@test
def baseline_analysis_is_write_once():
    bl = _script("baseline_jpeg2000")
    rng = np.random.default_rng(0)
    table = (np.sort(rng.integers(8, 2000, (10, 6)), 1), np.sort(rng.uniform(15, 40, (10, 6)), 1), np.full(10, 12.0))
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "res"
        out.mkdir()
        (out / "V7.csv").write_text("old")
        bl.load = lambda split: (_ for _ in ()).throw(AssertionError("analysis ran"))
        _refused(lambda: bl.analyze("x", out), "V7.csv", "--replace")
        bl.load = lambda split: table
        bl.analyze("x", out, replace=True)
        moved = list(out.glob("archive/*/V7.csv"))
        assert len(moved) == 1 and moved[0].read_text() == "old"
        assert (out / "V7.csv").read_text().startswith("c,k,snr_db") and (out / "V8.csv").exists()


def _write_csv(path, rows):
    import csv
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _head():
    import subprocess
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


@test
def result_check_finds_test_rows_and_strays():
    import json
    from types import SimpleNamespace
    from jscc.experiments import TRAIN
    spec = importlib.util.spec_from_file_location("check_results", ROOT / "checks" / "check_results.py")
    cr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cr)
    head = _head()
    with tempfile.TemporaryDirectory() as tmp:
        runs, res = Path(tmp) / "runs", Path(tmp) / "results"
        for name, epochs in (("awgn_c16_adj_s0", 100), ("awgn_c16_const_s0", 2)):
            (runs / name).mkdir(parents=True)
            (runs / name / "args.json").write_text(json.dumps({**TRAIN, "epochs": epochs}))
            (runs / name / "done.json").write_text(json.dumps({"epochs": epochs, "model_sha": "abc"}))
            _write_csv(res / "V1" / f"{name}.csv", [
                dict(suite="V1", run=name, snr_db=float(s), psnr=20 + s / 2, psnr_by_draw=f"{20 + s / 2}",
                     n_images=10000 if epochs == 100 else 500, git_commit=head, model_sha="abc") for s in range(-5, 21)])
        _write_csv(res / "V1" / "awgn_c16_adj_s9.csv", [dict(suite="V1", run="awgn_c16_adj_s9", snr_db=0.0, psnr=1,
                   psnr_by_draw="1", n_images=10000, git_commit=head + "-dirty", model_sha="abc")])
        v7 = [dict(c=16, snr_db=0.0, scheme=s, psnr=20.0, n_images=10000, git_commit="0" * 40)
              for s in ("capacity", "fbl_chosen")]
        _write_csv(res / "V7.csv", v7)
        for stray in ("notes.csv", "archive/1/V1/x.csv", "cache/x.csv"):
            _write_csv(res / stray, v7)
        a = SimpleNamespace(results=str(res), runs_dir=str(runs), n_images=10000, tol_db=0.01, final=False)
        fails, warns = cr.check(a)
        text = "\n".join(fails)
        assert "notes.csv: not a CSV of a known suite" in text and "archive" not in text and "cache" not in text
        assert "V1: runs that the suite does not use ['awgn_c16_adj_s9']" in text
        assert "V1 awgn_c16_const_s0: n_images [500]" in text
        assert "V1 awgn_c16_const_s0: training values ['epochs'] differ" in text
        assert "V1 awgn_c16_adj_s9: no done.json" in text and "dirty tree" in text
        assert f"commit '{'0' * 40}'" in text and f"commit '{head}'" not in text
        assert not any("awgn_c16_adj_s0:" in f for f in fails), fails
        assert any(w.startswith("V2: 24 of 24 runs missing") for w in warns) and "V8.csv missing" in warns
        assert not any("missing" in f for f in fails if not f.startswith("V7: rows differ"))
        assert any("cannot compare the code of commits" in f for f in fails)
        a.final = True
        fails, _ = cr.check(a)
        assert any(f.startswith("V2: 24 of 24 runs missing") for f in fails) and "V8.csv missing" in fails
        a.runs_dir, a.final = str(runs / "absent"), False  # a checkout without runs/: no crash
        assert any(w.startswith("no runs folder") for w in cr.check(a)[1])


@test
def result_check_scopes_to_the_staged_suites():
    """A call with --suites V7 V8 checks the baselines without asking for V1 rows of every finished run."""
    import json
    from types import SimpleNamespace
    from jscc.experiments import TRAIN
    cr = _module("checks/check_results.py", "check_results")
    head = _head()
    exp7, exp8 = cr.baseline_grids()
    v7 = [dict(c=int(c), snr_db=s, scheme=scheme, p_target=p, psnr=30.0 if scheme == "capacity" else 20 + float(p),
               n_images=10000, git_commit=head) for c, s, scheme, p in sorted(exp7)]
    for c, s in {(r["c"], r["snr_db"]) for r in v7}:
        next(r for r in v7 if (r["c"], r["snr_db"]) == (c, s) and r["scheme"] == "fbl")["scheme"] = "fbl_chosen"
    chosen = {(r["c"], r["snr_db"]): r["psnr"] for r in v7 if r["scheme"] == "fbl_chosen"}
    v8 = [dict(c=int(c), snr_db=s, source=src, psnr=chosen[(int(c), s)] if src == "offset:+0" else 15.0,
               n_images=10000, git_commit=head) for c, s, src in sorted(exp8)]
    with tempfile.TemporaryDirectory() as tmp:
        runs, res = Path(tmp) / "runs", Path(tmp) / "results"
        (runs / "awgn_c16_adj_s0").mkdir(parents=True)  # finished, no V1 rows yet
        (runs / "awgn_c16_adj_s0" / "args.json").write_text(json.dumps(TRAIN))
        (runs / "awgn_c16_adj_s0" / "done.json").write_text(json.dumps({"epochs": TRAIN["epochs"], "model_sha": "a"}))
        _write_csv(res / "V7.csv", v7)
        _write_csv(res / "V8.csv", v8)
        a = SimpleNamespace(results=str(res), runs_dir=str(runs), n_images=10000, tol_db=0.01, final=False, suites=None)
        assert "V1: no rows for ['awgn_c16_adj_s0']" in cr.check(a)[0]
        a.suites = ["V7", "V8"]
        fails, warns = cr.check(a)
        assert fails == [] and warns == [], (fails, warns)
        a.final = True
        assert cr.check(a)[0] == ["V1: no rows for ['awgn_c16_adj_s0']"]
        a.final = False
        _write_csv(res / "V7.csv", v7[1:])
        assert any(f.startswith("V7: rows differ") for f in cr.check(a)[0])
        _write_csv(res / "V7.csv", v7)
        # rows of a suite that is not staged still count for the commit and evaluation-code checks
        _write_csv(res / "V1" / "awgn_c8_adj_s0.csv", [dict(suite="V1", run="awgn_c8_adj_s0", snr_db=0.0, psnr=1.0,
                   psnr_by_draw="1", n_images=5, git_commit="0" * 40, model_sha="a")])
        fails = cr.check(a)[0]
        assert any("not an ancestor of HEAD" in f for f in fails) and any("cannot compare" in f for f in fails), fails
        assert not any("n_images" in f or "V1 awgn_c8" in f for f in fails), fails
        a.suites = []
        assert any("not an ancestor of HEAD" in f for f in cr.check(a)[0])


def _fake_rayleigh_draws(res, adj_draws):
    """Rayleigh c = 16 at 10 dB: V1 rows of adj and const with 5 draws (adj_draws per seed, const fixed), V2 rows
    of adj (2 draws) with the true SNR and offset +1 at both sides. G = adj - const, L = 0.5 dB."""
    const = [29.0, 29.0, 29.0, 29.0, 29.0]
    for seed in range(3):
        for kind, draws in (("adj", adj_draws[seed]), ("const", const)):
            _write_csv(res / "V1" / f"rayleigh_c16_{kind}_s{seed}.csv", [dict(
                run=f"rayleigh_c16_{kind}_s{seed}", channel="rayleigh", c=16, kind=kind, seed=seed, snr_db=10.0,
                enc="true", dec="true", psnr=sum(draws) / 5, draws=5, psnr_by_draw=";".join(f"{v:.6f}" for v in draws))])
        true2 = sum(adj_draws[seed][:2]) / 2
        _write_csv(res / "V2" / f"rayleigh_c16_adj_s{seed}.csv", [dict(
            run=f"rayleigh_c16_adj_s{seed}", channel="rayleigh", c=16, kind="adj", seed=seed, snr_db=10.0, enc=e, dec=e,
            psnr=true2 - x, draws=2, psnr_by_draw="") for e, x in (("true", 0.0), ("offset:+1", 0.5))])


@test
def rayleigh_gain_minus_loss_on_matched_draws():
    """G of V1 over 5 draws against G over the 2 draws of V2; a claim that changes is marked, not printed."""
    import contextlib
    import io
    import json
    claims, cn = _script("claims"), _module("checks/check_numbers.py", "check_numbers")
    cid = "GainMinusLossOffsetBothRayCSixteenEpsPlusOneTen"
    steady = [[30.0] * 5, [30.1] * 5, [30.05] * 5]  # every draw alike: matching changes nothing
    with tempfile.TemporaryDirectory() as tmp:
        _fake_rayleigh_draws(Path(tmp) / "a" / "results", steady)
        c = {x["id"]: x for x in claims.all_claims(Path(tmp) / "a" / "results")}
        m = c[cid]["matched_draws"]
        assert c[cid]["tex"] == "0.55" and m["draws"] == 2 and m["tex"] == "0.55" and m["changed"] is False, (c[cid], m)
        assert claims.status(c[cid]) == "ok" and "matched_draws" not in c["GainMinusLossOffsetBothAwgnCSixteenEpsPlusOneTen"]
        # draws 0 and 1 of adj higher than draws 2 to 4: G over 5 draws and G over 2 draws differ
        moved = [[30.4, 30.4, 29.6, 29.6, 30.0], [30.5, 30.5, 29.7, 29.7, 30.1], [30.45, 30.45, 29.65, 29.65, 30.05]]
        res = Path(tmp) / "b" / "results"
        _fake_rayleigh_draws(res, moved)
        c = {x["id"]: x for x in claims.all_claims(res)}
        m = c[cid]["matched_draws"]
        assert m["changed"] is True and m["tex"] != c[cid]["tex"] and claims.status(c[cid]) == "draw_sensitive", m
        assert claims.status(c["GainAdjConstRayCSixteenTen"]) == "ok"  # only the Rayleigh G - L claims are marked
        # a claim that fails the rule and changes keeps its fail mark (it is never stated as a result)
        _fake_rayleigh_draws(Path(tmp) / "f" / "results", [moved[0], [29.2] * 5, moved[2]])
        f = {x["id"]: x for x in claims.all_claims(Path(tmp) / "f" / "results")}[cid]
        assert f["passes_rule"] is False and f["matched_draws"]["changed"] and claims.status(f) == "fails_rule", f
        # it prints with both marks, the fading-draws mark and the fail mark
        ftex = claims.numbers_tex([f])
        assert f"\\FailingClaimValue{{{cid}}}{{{f['tex']}\\ClaimDrawsMark}}" in ftex, ftex
        assert f"\\FailingClaimValue{{{cid}SeedOne}}{{{f['per_seed_tex']['1']}\\ClaimDrawsMark}}" in ftex
        assert claims.html_entries([f])[cid]["text"] == f"{f['tex']} {claims.DRAWS_MARK} {claims.FAIL_MARK}"
        # claims.py matched_draws: the mean and the rule stay, but a printed seed value changes
        seedwise = [[30.0, 30.0, 30.0, 30.0, 30.05], [30.1] * 5, [30.05, 30.05, 30.05, 30.05, 30.0]]
        _fake_rayleigh_draws(Path(tmp) / "s" / "results", seedwise)
        x = {x["id"]: x for x in claims.all_claims(Path(tmp) / "s" / "results")}[cid]
        m = x["matched_draws"]
        assert (x["tex"], m["tex"], x["passes_rule"], m["passes_rule"]) == ("0.55", "0.55", True, True), (x, m)
        assert x["per_seed_tex"]["0"] == "0.51" and m["per_seed_tex"]["0"] == "0.50", (x, m)
        assert m["changed"] is True and claims.status(x) == "draw_sensitive", m
        assert f"\\newcommand{{\\{cid}SeedZero}}{{\\ClaimDrawSensitive" in claims.numbers_tex([x])
        tex = claims.numbers_tex(list(c.values()))
        assert f"\\DrawSensitiveValue{{{cid}}}" in tex and f"\\newcommand{{\\{cid}}}{{\\ClaimDrawSensitive{{{cid}}}}}" in tex
        assert f"\\newcommand{{\\{cid}SeedZero}}{{\\ClaimDrawSensitive" in tex
        assert claims.html_entries(list(c.values()))[cid]["text"].endswith(claims.DRAWS_MARK)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            claims.main(["--results", str(res), "--out", str(Path(tmp) / "b" / "out")])
        assert f"FLAG {cid}" in log.getvalue() and "1 change" in log.getvalue(), log.getvalue()
        stored = json.loads((Path(tmp) / "b" / "out" / "claims.json").read_text())["claims"]
        assert next(x for x in stored if x["id"] == cid)["matched_draws"]["changed"] is True
        # the report may print it only through \DrawSensitiveClaim{}
        root = _number_root(Path(tmp) / "ck")
        shutil.rmtree(root / "results")
        _fake_rayleigh_draws(root / "results", moved)
        claims.ROOT = root
        claims.main([])
        allow = ROOT / "checks" / "literal_allowlist.txt"
        main = root / "report" / "main.tex"
        for line, part in ((f"\\{cid}~dB", "changes with the fading draws"),
                           (f"\\FailedClaim{{{cid}}}", "not a claim that fails the rule"),
                           ("\\DrawSensitiveClaim{GainAdjConstRayCSixteenTen}", "not a claim that changes")):
            main.write_text("\\input{numbers}" + line + "\n")
            assert any(part in f for f in cn.check(root, allow)), line
        main.write_text(f"\\input{{numbers}}\\DrawSensitiveClaim{{{cid}}}~dB\n")
        assert cn.check(root, allow) == [], cn.check(root, allow)


def _fake_results(res):
    """V1 rows of adj and const (AWGN, c = 16, 3 seeds) at 10 and 11 dB; V3 rows of adj at 10 dB (true, 4 pilots,
    energy estimate at the decoder, 1 dB quantizer); V2 rows of adj at 10 dB (true, offset +1 at both sides)."""
    adj = {10.0: [30.0, 30.2, 30.1], 11.0: [30.0, 30.0, 30.0]}
    const = {10.0: [29.0, 29.1, 29.0], 11.0: [29.5, 30.2, 29.9]}
    for kind, values in (("adj", adj), ("const", const)):
        for seed in range(3):
            _write_csv(res / "V1" / f"awgn_c16_{kind}_s{seed}.csv", [
                dict(run=f"awgn_c16_{kind}_s{seed}", channel="awgn", c=16, kind=kind, seed=seed, snr_db=s,
                     enc="true", dec="true", psnr=v[seed]) for s, v in values.items()])
    losses = {"pilot:4": (0.2, 0.3, 0.25), "energy": (0.1, 0.1, 0.1), "quant1": (0.05, 0.0, 0.02)}
    rows = []
    for seed in range(3):
        rows.append(dict(c=16, kind="adj", seed=seed, snr_db=10.0, enc="true", dec="true", psnr=adj[10.0][seed]))
        for src, d in losses.items():
            enc, dec = (("true", "energy") if src == "energy" else (src, src))
            rows.append(dict(c=16, kind="adj", seed=seed, snr_db=10.0, enc=enc, dec=dec, psnr=adj[10.0][seed] - d[seed]))
    _write_csv(res / "V3" / "awgn_c16_adj.csv", rows)
    for seed, d in enumerate((0.5, 0.6, 0.55)):
        _write_csv(res / "V2" / f"awgn_c16_adj_s{seed}.csv", [
            dict(channel="awgn", c=16, kind="adj", seed=seed, snr_db=10.0, enc=e, dec=e, psnr=adj[10.0][seed] - x)
            for e, x in (("true", 0.0), ("offset:+1", d))])


def _fake_rayleigh(res, seeds=(0, 1, 2)):
    """V1 rows of the four Rayleigh kinds, both c, on the full V1 grid (for the figure v1_rayleigh)."""
    from jscc.experiments import SUITE_SNRS
    for c in (16, 8):
        for i, kind in enumerate(("blind", "const", "adj", "inst")):
            for seed in seeds:
                _write_csv(res / "V1" / f"rayleigh_c{c}_{kind}_s{seed}.csv", [
                    dict(run=f"rayleigh_c{c}_{kind}_s{seed}", channel="rayleigh", c=c, kind=kind, seed=seed, snr_db=s,
                         enc="true", dec="true", psnr=15 + s / 2 + i * 0.3 + seed * 0.1) for s in SUITE_SNRS["V1"]])


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _main_claims(ck):
    """Run claims.py as if ck were this checkout (ck/results is then the main results folder)."""
    claims = _script("claims")
    claims.ROOT = ck
    claims.main([])
    return claims


@test
def claims_from_a_fake_results_folder():
    import json
    with tempfile.TemporaryDirectory() as tmp:
        ck = _checkout(tmp)
        _fake_results(ck / "results")
        claims = _main_claims(ck)
        out = {c["id"]: c for c in json.loads((ck / "results" / "claims.json").read_text())["claims"]}
        tex = (ck / "report" / "numbers.tex").read_text()
        gen = json.loads((ck / "generated" / "numbers.json").read_text())
        assert (ck / "report" / "litnumbers.tex").exists() and (ck / "generated" / "claims_include.html").exists()
    g = out["GainAdjConstAwgnCSixteenTen"]
    close(g["value"], 3.2 / 3, 1e-9)
    assert g["passes_rule"] is True and g["unit"] == "dB" and g["tex"] == "1.07" and len(g["sources"]) == 6
    assert set(g["per_seed"]) == {"0", "1", "2"} and g["terms"][1]["filter"]["kind"] == "const"
    assert out["GainAdjConstAwgnCSixteenEleven"]["passes_rule"] is False
    m = out["GainMinusLossCSixteenNFourTen"]
    close(m["value"], (0.8 + 0.8 + 0.85) / 3, 1e-9)
    assert m["passes_rule"] is True
    # G - L for every SNR source
    close(out["GainMinusLossEnergyCSixteenTen"]["value"], (0.9 + 1.0 + 1.0) / 3, 1e-9)
    close(out["GainMinusLossQuantCSixteenTen"]["value"], (0.95 + 1.1 + 1.08) / 3, 1e-9)
    close(out["GainMinusLossOffsetBothAwgnCSixteenEpsPlusOneTen"]["value"], (0.5 + 0.5 + 0.55) / 3, 1e-9)
    for cid in ("GainMinusLossOffsetBothRayCSixteenEpsPlusOneTen", "GainMinusLossOffsetEncAwgnCEightEpsMinusFourZero",
                "GainMinusLossOffsetDecRayCEightEpsPlusFourTwenty", "GainMinusLossPilotEnergyCEightNSixtyFourTwenty"):
        assert cid in out and out[cid]["missing"], cid
    for cid in ("PsnrJpegCapacityCSixteenTen", "GainAdjOverJpegCapacityCSixteenTen", "GainAdjConstAwgnCSixteenTwelve"):
        assert out[cid]["value"] is None and out[cid]["per_seed"] == {} and out[cid]["missing"], cid
    assert "results/V7.csv missing" in out["PsnrJpegCapacityCSixteenTen"]["missing"]
    # numbers.tex: plain number only for a passing claim; a failing one stops LaTeX unless \FailedClaim is used
    assert r"\newcommand{\GainAdjConstAwgnCSixteenTen}{1.07}" in tex
    assert r"\newcommand{\GainAdjConstAwgnCSixteenTenSeedOne}{1.10}" in tex
    assert r"\FailingClaimValue{GainAdjConstAwgnCSixteenEleven}{0.13}" in tex
    assert r"\newcommand{\GainAdjConstAwgnCSixteenEleven}{\ClaimFailsRule{GainAdjConstAwgnCSixteenEleven}}" in tex
    assert r"\FailingClaimValue{GainAdjConstAwgnCSixteenElevenSeedOne}{\ensuremath{-}0.20}" in tex
    assert "{0.13}" not in tex.replace(r"\FailingClaimValue{GainAdjConstAwgnCSixteenEleven}{0.13}", "")
    assert r"\newcommand{\PsnrJpegCapacityCSixteenTen}{\ClaimMissing{PsnrJpegCapacityCSixteenTen}}" in tex
    assert "SMOKE" not in tex and gen["smoke"] is False
    assert gen["claims"]["GainAdjConstAwgnCSixteenEleven"] == dict(status="fails_rule", text="0.13 (fails the claim rule)")
    assert gen["claims"]["GainAdjConstAwgnCSixteenElevenSeedOne"]["text"] == "\u22120.20 (fails the claim rule)"
    assert gen["claims"]["PsnrJpegCapacityCSixteenTen"] == dict(status="missing", text="??")
    assert claims.tex_value(-0.004, 2) == "0.00" and claims.tex_value(-1.234, 2) == r"\ensuremath{-}1.23"
    assert claims.passes_rule([1.0, 1.1, 1.2]) and not claims.passes_rule([0.1, 0.5, 0.3])
    assert not claims.passes_rule([1.0, 1.1])


def _fake_comparison_results(res):
    """AWGN c = 16 at 10 dB. V1 rows of blind, const, adj (3 seeds) and the 4 fixed models (2 seeds); V3 rows of
    adj and robust with 4 pilots (pilots or energy at the decoder); V2 rows of adj with offsets +-1; V45 rows (seed 0)
    of adj, const, blind and robust at 20 dB."""
    v1 = dict(blind=(28.0, 28.1, 28.2), const=(29.0, 29.3, 29.1), adj=(30.0, 30.2, 30.1))
    for kind, values in v1.items():
        for seed in range(3):
            _write_csv(res / "V1" / f"awgn_c16_{kind}_s{seed}.csv", [dict(
                run=f"awgn_c16_{kind}_s{seed}", channel="awgn", c=16, kind=kind, seed=seed, snr_db=10.0, enc="true",
                dec="true", psnr=values[seed])])
    fixed = {1: (28.0, 28.0), 7: (30.4, 30.1), 13: (30.3, 30.5), 19: (27.0, 27.0)}  # best by mean: 13
    for t, values in fixed.items():
        for seed in range(2):
            _write_csv(res / "V1" / f"awgn_c16_fixed{t}_s{seed}.csv", [dict(
                run=f"awgn_c16_fixed{t}_s{seed}", channel="awgn", c=16, kind="fixed", seed=seed, snr_db=10.0,
                enc="true", dec="true", psnr=values[seed])])
    v3 = {"adj": {("true", "true"): 30.0, ("pilot:4", "pilot:4"): 29.5, ("pilot:4", "energy"): 29.3},
          "robust": {("true", "true"): 29.9, ("pilot:4", "pilot:4"): 29.8, ("pilot:4", "energy"): 29.7}}
    for kind, conds in v3.items():
        for seed in range(3):
            _write_csv(res / "V3" / f"awgn_c16_{kind}_s{seed}.csv", [dict(
                c=16, kind=kind, seed=seed, snr_db=10.0, enc=e, dec=d, psnr=v + 0.1 * seed * (kind == "robust"))
                for (e, d), v in conds.items()])
    v2 = {("true", "true"): 30.0, ("offset:+1", "offset:+1"): 29.0, ("offset:-1", "offset:-1"): 29.6,
          ("offset:+1", "true"): 29.2, ("offset:-1", "true"): 29.7, ("true", "offset:+1"): 29.9, ("true", "offset:-1"): 29.8}
    for seed in range(3):
        _write_csv(res / "V2" / f"awgn_c16_adj_s{seed}.csv", [dict(
            channel="awgn", c=16, kind="adj", seed=seed, snr_db=10.0, enc=e, dec=d, psnr=v - 0.01 * seed)
            for (e, d), v in v2.items()])
    for kind, v in (("adj", 31.0), ("const", 28.5), ("blind", 28.4), ("robust", 30.0)):
        _write_csv(res / "V45" / f"awgn_c16_{kind}_s0.csv", [dict(
            run=f"awgn_c16_{kind}_s0", c=16, kind=kind, seed=0, snr_db=20.0, enc="true", dec="true", power="image",
            psnr=v, lpips=0.2)])


@test
def loss_digital_minus_adj_per_seed():
    """L_digital - L_adj per adj seed, by hand. The digital link has no seeds; the mark says so."""
    claims = _script("claims")
    with tempfile.TemporaryDirectory() as tmp:
        res = Path(tmp) / "results"
        _write_csv(res / "V8.csv", [dict(c=16, snr_db=10.0, source=src, psnr=v) for src, v in (
            ("offset:+0", 27.0), ("offset:+1", 26.5), ("pilot:4", 26.0))])
        both, pilot = (29.0, 29.2, 29.1), (29.5, 29.4, 29.7)  # adj, per seed; the true-SNR row is 30.0
        for seed in range(3):
            _write_csv(res / "V2" / f"awgn_c16_adj_s{seed}.csv", [dict(
                channel="awgn", c=16, kind="adj", seed=seed, snr_db=10.0, enc=e, dec=d, psnr=v)
                for (e, d), v in {("true", "true"): 30.0, ("offset:+1", "offset:+1"): both[seed]}.items()])
            _write_csv(res / "V3" / f"awgn_c16_adj_s{seed}.csv", [dict(
                c=16, kind="adj", seed=seed, snr_db=10.0, enc=e, dec=d, psnr=v)
                for (e, d), v in {("true", "true"): 30.0, ("pilot:4", "pilot:4"): pilot[seed]}.items()])
        c = {x["id"]: x for x in claims.all_claims(res)}
        o, p = c["LossDigitalMinusAdjCSixteenEpsPlusOneTen"], c["LossDigitalMinusAdjPilotCSixteenNFourTen"]
        # offsets: L_digital = 27.0 - 26.5 = 0.5; L_adj = 1.0, 0.8, 0.9; the differences are -0.5, -0.3, -0.4
        assert [round(o["per_seed"][s], 9) for s in "012"] == [-0.5, -0.3, -0.4] and o["passes_rule"] is True, o
        close(o["value"], -0.4, 1e-9)
        # pilots: L_digital = 27.0 - 26.0 = 1.0; L_adj = 0.5, 0.6, 0.3; the differences are 0.5, 0.4, 0.7
        assert [round(p["per_seed"][s], 9) for s in "012"] == [0.5, 0.4, 0.7] and p["passes_rule"] is True, p
        close(p["value"], 0.5333333333, 1e-9)
        assert o["seed_note"] == "seed range from adj only"
        tex = claims.numbers_tex(list(c.values()))
        assert r"\newcommand{\LossDigitalMinusAdjCSixteenEpsPlusOneTen}{\ensuremath{-}0.40\SeedNoteMark{seed range from adj only}}" in tex
        assert claims.html_entries(list(c.values()))["LossDigitalMinusAdjCSixteenEpsPlusOneTen"]["text"] == \
            "\u22120.40 (seed range from adj only)"


@test
def comparison_claims():
    """The new differences, each equal to the difference of the claims it compares, with
    the claim rule; adj - best fixed model (2 seeds) and Kodak (1 seed) are levels marked as not claimable."""
    import json
    claims, cn = _script("claims"), _module("checks/check_numbers.py", "check_numbers")
    with tempfile.TemporaryDirectory() as tmp:
        res = Path(tmp) / "results"
        _fake_comparison_results(res)
        c = {x["id"]: x for x in claims.all_claims(res)}

        def per_seed(cid):
            return [c[cid]["per_seed"][str(s)] for s in (0, 1, 2)]

        def diff(a, b):
            return [x - y for x, y in zip(per_seed(a), per_seed(b))]

        g = c["GainConstBlindAwgnCSixteenTen"]
        assert [round(v, 9) for v in per_seed(g["id"])] == [1.0, 1.2, 0.9] and g["passes_rule"] is True, g
        assert g["terms"][0]["filter"]["kind"] == "const" and g["terms"][1]["filter"]["kind"] == "blind"
        r = c["GainRobustAdjPilotCSixteenNFourTen"]  # robust(pilot:4) - adj(pilot:4) = 0.3, 0.4, 0.5
        assert [round(v, 9) for v in per_seed(r["id"])] == [0.3, 0.4, 0.5] and r["passes_rule"] is True, r
        for new, a, b in (("LossEncMinusDecAdjAwgnCSixteenEpsPlusOneTen", "LossOffsetEncAdjAwgnCSixteenEpsPlusOneTen",
                           "LossOffsetDecAdjAwgnCSixteenEpsPlusOneTen"),
                          ("LossEncMinusDecAdjAwgnCSixteenEpsMinusOneTen", "LossOffsetEncAdjAwgnCSixteenEpsMinusOneTen",
                           "LossOffsetDecAdjAwgnCSixteenEpsMinusOneTen"),
                          ("LossSignBothAdjAwgnCSixteenEpsPlusOneTen", "LossOffsetBothAdjAwgnCSixteenEpsPlusOneTen",
                           "LossOffsetBothAdjAwgnCSixteenEpsMinusOneTen"),
                          ("LossSignEncAdjAwgnCSixteenEpsPlusOneTen", "LossOffsetEncAdjAwgnCSixteenEpsPlusOneTen",
                           "LossOffsetEncAdjAwgnCSixteenEpsMinusOneTen"),
                          ("LossSignDecAdjAwgnCSixteenEpsPlusOneTen", "LossOffsetDecAdjAwgnCSixteenEpsPlusOneTen",
                           "LossOffsetDecAdjAwgnCSixteenEpsMinusOneTen"),
                          ("LossEnergyMinusPilotDecAdjCSixteenNFourTen", "LossPilotEnergyAdjCSixteenNFourTen",
                           "LossPilotAdjCSixteenNFourTen")):
            assert c[new]["passes_rule"] is not None and not c[new]["missing"], c[new]
            for x, y in zip(per_seed(new), diff(a, b)):
                close(x, y, 1e-9)
        close(c["LossEncMinusDecAdjAwgnCSixteenEpsPlusOneTen"]["value"], 0.8 - 0.1, 1e-9)  # enc +1 costs more
        close(c["LossSignBothAdjAwgnCSixteenEpsPlusOneTen"]["value"], 1.0 - 0.4, 1e-9)
        assert not any(i.startswith("LossSign") and "EpsMinus" in i for i in c)  # eps > 0 only
        assert "LossEncMinusDecInstRayCEightEpsPlusFourTwenty" in c and "LossSignDecRobustAwgnCEightEpsFourTen" not in c
        # adj (3-seed mean 30.1) - the best fixed model (2-seed mean, fixed13: 30.4 > 30.25), no rule, no per-seed
        b = c["GainAdjBestFixedCSixteenTen"]
        assert b["best_fixed"] == 13 and b["passes_rule"] is None and b["no_claim"] == "two seeds", b
        assert b["seeds"] is None and b["per_seed"] == {} and b["seed_note"].endswith("on the same two seeds"), b
        close(b["value"], 30.1 - 30.4, 1e-9)
        assert any(x.endswith("awgn_c16_adj_s2.csv") for x in b["sources"]), b["sources"]  # all 3 adj seeds
        assert c["BestFixedSnrCSixteenTen"]["tex"] == "13" and c["BestFixedSnrCSixteenTen"]["passes_rule"] is None
        k = c["KodakGainAdjConstCSixteenImageTwenty"]
        assert k["tex"] == "2.50" and k["passes_rule"] is None and k["no_claim"] == "one seed" and k["seeds"] == [0], k
        close(c["KodakCostRobustCSixteenImageTwenty"]["value"], 1.0, 1e-9)
        close(c["KodakGainConstBlindCSixteenImageTwenty"]["value"], 0.1, 1e-9)
        assert c["KodakGainAdjBlindCEightTileTwenty"]["missing"] and c["GainAdjBestFixedCEightTen"]["missing"]
        tex = claims.numbers_tex(list(c.values()))
        assert r"\newcommand{\GainAdjBestFixedCSixteenTen}{\ensuremath{-}0.30\NoClaimMark{two seeds}\SeedNoteMark{best fixed model chosen on the same two seeds}}" in tex
        assert "GainAdjBestFixedCSixteenTenSeedOne" not in tex
        assert r"\newcommand{\KodakGainAdjConstCSixteenImageTwenty}{2.50\NoClaimMark{one seed}}" in tex
        assert r"\newcommand{\KodakGainAdjConstCSixteenImageTwentySeedZero}" not in tex
        assert r"\newcommand{\GainAdjBestFixedCEightTen}{\ClaimMissing{GainAdjBestFixedCEightTen}}" in tex
        html = claims.html_entries(list(c.values()))
        assert html["GainAdjBestFixedCSixteenTen"]["text"] == "\u22120.30 (two seeds, no claim) (best fixed model chosen on the same two seeds)"
        assert html["KodakGainAdjConstCSixteenImageTwenty"]["text"] == "2.50 (one seed, no claim)"
        # check_numbers: the framework macro of the mark cannot be redefined by hand
        root = _number_root(Path(tmp) / "ck")
        shutil.rmtree(root / "results")
        _fake_comparison_results(root / "results")
        _main_claims(root)
        stored = json.loads((root / "results" / "claims.json").read_text())["claims"]
        assert next(x for x in stored if x["id"] == "GainAdjBestFixedCSixteenTen")["best_fixed"] == 13
        allow = ROOT / "checks" / "literal_allowlist.txt"
        main = root / "report" / "main.tex"
        main.write_text("\\input{numbers}adj against the best fixed model: \\GainAdjBestFixedCSixteenTen~dB.\n")
        assert cn.check(root, allow) == [], cn.check(root, allow)
        main.write_text("\\input{numbers}\\renewcommand{\\NoClaimMark}[1]{}\n")
        assert any("by hand" in f for f in cn.check(root, allow))


@test
def passing_claims_never_print_zero():
    """A claim that passes the rule but would print 0.00 prints with the fewest decimals from 3
    up at which neither its mean nor a seed value is zero. A claim that fails keeps 2 decimals."""
    claims = _script("claims")
    gaps = {10.0: (0.0011, 0.0012, 0.0013), 11.0: (0.00011, 0.00012, 0.00013), 12.0: (0.001, -0.001, 0.002),
            13.0: (0.004, 0.014, 0.014), 14.0: (0.5, 0.6, 0.55)}
    with tempfile.TemporaryDirectory() as tmp:
        res = Path(tmp) / "results"
        for seed in range(3):
            for kind in ("adj", "const"):
                _write_csv(res / "V1" / f"awgn_c16_{kind}_s{seed}.csv", [dict(
                    run=f"awgn_c16_{kind}_s{seed}", channel="awgn", c=16, kind=kind, seed=seed, snr_db=s, enc="true",
                    dec="true", psnr=30.0 + (g[seed] if kind == "adj" else 0.0)) for s, g in gaps.items()])
        c = {x["id"]: x for x in claims.all_claims(res)}
    expect = {"Ten": (True, 3, "0.001", ["0.001", "0.001", "0.001"]),
              "Eleven": (True, 4, "0.0001", ["0.0001", "0.0001", "0.0001"]),
              "Twelve": (False, 2, "0.00", ["0.00", "0.00", "0.00"]),
              "Thirteen": (True, 3, "0.011", ["0.004", "0.014", "0.014"]),
              "Fourteen": (True, 2, "0.55", ["0.50", "0.60", "0.55"])}
    for snr, (passes, digits, tex, seeds) in expect.items():
        x = c["GainAdjConstAwgnCSixteen" + snr]
        assert (x["passes_rule"], x["digits"], x["tex"]) == (passes, digits, tex), x
        assert [x["per_seed_tex"][s] for s in ("0", "1", "2")] == seeds, x
    tex = claims.numbers_tex(list(c.values()))
    assert r"\newcommand{\GainAdjConstAwgnCSixteenTen}{0.001}" in tex
    assert r"\newcommand{\GainAdjConstAwgnCSixteenThirteenSeedZero}{0.004}" in tex
    assert r"\FailingClaimValue{GainAdjConstAwgnCSixteenTwelve}{0.00}" in tex
    assert c["PsnrAdjAwgnCSixteenTen"]["digits"] == 2 and c["PsnrAdjAwgnCSixteenTen"]["passes_rule"] is None
    assert claims.visible_digits([1e-9], 2) == claims.MAX_DIGITS and claims.visible_digits([0.02], 2) == 2


@test
def generated_levels():
    """The shares of the CSV columns frac_energy_floor and frac_side_outside_train_range, the
    training statistics of runs/*/log.csv and the false-pass rate of the claim rule are generated macros."""
    import csv
    claims, dn = _script("claims"), _script("design_numbers")
    cr = _module("checks/check_runs.py", "check_runs")
    from jscc.experiments import all_runs
    with tempfile.TemporaryDirectory() as tmp:
        res = Path(tmp) / "results"
        for seed in range(3):
            _write_csv(res / "V3" / f"awgn_c16_adj_s{seed}.csv", [dict(
                c=16, kind="adj", seed=seed, snr_db=20.0, enc=e, dec=d, psnr=30.0, frac_side_outside_train_range=f,
                frac_energy_floor=g) for e, d, f, g in (("true", "energy", 0.0, 0.05 + 0.01 * seed),
                                                        ("pilot:1", "pilot:1", 0.6, ""))])
            _write_csv(res / "V1" / f"rayleigh_c16_inst_s{seed}.csv", [dict(
                run=f"rayleigh_c16_inst_s{seed}", channel="rayleigh", c=16, kind="inst", seed=seed, snr_db=0.0,
                enc="true", dec="true", psnr=20.0, frac_side_outside_train_range=0.63 + 0.001 * seed,
                frac_energy_floor="")])
        runs = Path(tmp) / "runs"
        for r in all_runs():  # every run: a falling loss and no clip, except two runs below
            mse, clip = [0.02 / e for e in range(1, 6)], [0.0] * 5
            if r["name"] == "awgn_c16_fixed19_s1":
                mse, clip = [0.02, 0.01, 0.05, 0.004, 0.012], [0.001, 0.0, 0.0128, 0.0, 0.0]
            if r["name"] == "awgn_c8_adj_s2":
                clip = [0.0, 0.0038, 0.0, 0.0, 0.0]
            _write_csv(runs / r["name"] / "log.csv", [dict(epoch=e + 1, lr=0.001, train_mse=m, frac_clipped=f)
                                                      for e, (m, f) in enumerate(zip(mse, clip))])
        c = {x["id"]: x for x in claims.all_claims(res)}
        close(c["FracEnergyFloorAdjCSixteenTwenty"]["value"], 6.0, 1e-9)
        assert c["FracEnergyFloorAdjCSixteenTwenty"]["unit"] == "%" and c["FracEnergyFloorAdjCSixteenTwenty"]["tex"] == "6.00"
        assert c["FracEnergyFloorAdjCSixteenTwenty"]["passes_rule"] is None
        assert c["FracSideOutsidePilotAdjCSixteenNOneTwenty"]["tex"] == "60.00"
        assert c["FracSideOutsideInstCSixteenZero"]["tex"] == "63.10"
        assert c["FracEnergyFloorRobustCSixteenTwenty"]["missing"]
        x = c["TrainSpikeEpochsAwgnCSixteenFixedNineteenSOne"]
        assert x["value"] == [3, 5] and x["tex"] == "3, 5" and x["sources"] == ["runs/awgn_c16_fixed19_s1/log.csv"], x
        assert c["TrainSpikeCountAwgnCSixteenFixedNineteenSOne"]["tex"] == "2"
        assert c["TrainSpikeEpochsRayCEightInstSTwo"]["tex"] == "none" and c["TrainSpikeCountRayCEightInstSTwo"]["tex"] == "0"
        assert c["TrainLossRatioMaxAwgnCSixteenFixedNineteenSOne"]["tex"] == "5.00"
        assert c["TrainClipMaxAwgnCSixteenFixedNineteenSOne"]["tex"] == "1.28"
        assert c["TrainClipMaxAwgnCEightAdjSTwo"]["tex"] == "0.38" and c["TrainClipMaxAwgnCEightAdjSOne"]["tex"] == "0.00"
        assert c["TrainClipMaxAll"]["tex"] == "1.28" and c["TrainSpikeRuns"]["tex"] == "1"
        assert len(c["TrainClipMaxAll"]["sources"]) == len(all_runs()) == 64
        # final against best: the fixture runs fall to 0.02/5 (final = best); the spike run ends at 0.012 over 0.004
        assert c["TrainFinalBestRatioMax"]["tex"] == "3.0000" and c["TrainFinalNotBestRuns"]["tex"] == "1"
        assert c["TrainFinalBestRatioRun"]["value"] == "awgn_c16_fixed19_s1"
        assert c["TrainFinalBestRatioRun"]["tex"] == r"\texttt{awgn\_c16\_fixed19\_s1}"
        assert claims.html_value(c["TrainFinalBestRatioRun"]["tex"]) == "awgn_c16_fixed19_s1"
        tex = claims.numbers_tex(list(c.values()))
        assert r"\newcommand{\TrainSpikeEpochsAwgnCSixteenFixedNineteenSOne}{3, 5}" in tex
        assert r"\newcommand{\FracSideOutsideInstCSixteenZeroSeedTwo}{63.20}" in tex
        (runs / "awgn_c8_adj_s2" / "log.csv").unlink()
        c = {x["id"]: x for x in claims.all_claims(res)}
        assert c["TrainClipMaxAwgnCEightAdjSTwo"]["missing"] and c["TrainSpikeRuns"]["missing"]
        assert not c["TrainClipMaxAwgnCEightAdjSOne"]["missing"]
    # the one definition of a spike, also in checks/check_runs.py
    assert cr.spike_epochs is not None and cr.spike_epochs([1.0, 3.0, 2.0, 5.0]) == [2, 4] == claims.spike_epochs([1, 3, 2, 5])
    assert "spike_epochs(mse)" in (ROOT / "checks" / "check_runs.py").read_text()
    # the false-pass rate: the vector rule equals passes_rule, and the chunked draws equal one draw of the same seed
    v = np.random.default_rng(0).standard_normal((20000, 3))
    loop = [claims.passes_rule(list(row)) for row in v]
    assert list(dn.rule_passes(v)) == loop
    assert dn.false_pass_rate(20000, 0, chunk=7000) == sum(loop) / 20000
    vals = dict(re.findall(r"\\newcommand\{\\(Design\w+)\}\{([^}]*)\}", dn.design_tex()))
    assert vals["DesignRuleFalsePass"] == claims.fixed(100 * dn.false_pass_rate(), 1)
    assert vals["DesignRuleFalsePassTrials"] == f"{dn.FALSE_PASS_TRIALS:,}"


ATTACKS = [  # (source line, a part of the expected failure); every line must fail on its own
    (r"G is \SI{1.2}{\decibel}.", "'1.2 dB'"), (r"G is \SI{1.2}{dB}.", "'1.2 dB'"), (r"G is \qty{1.2}{dB}.", "'1.2 dB'"),
    (r"SSIM \num{0.91}.", "'0.91'"), (r"\num{12345} weights", "'12345'"), (r"\SIrange{1}{3}{\decibel}", "'1 dB'"),
    (r"\newcommand{\mygain}{1.2}G is \mygain~dB.", "\\mygain holds a number"),
    (r"\def\mygain{1.2}", "\\mygain holds a number"), (r"\let\x=1", "\\x holds a number"),
    (r"\setcounter{gain}{12}", "holds a number"), ("A gain of 1.2 decibels.", "'1.2 dB'"),
    ("A gain of 12 percent.", "'12 %'"), ("13.2 per cent of blocks", "'13.2 %'"), ("2 percentage points", "'2 %'"),
    ("the gain reaches 2 dB", "'2 dB'"), ("robust loses only 0.5 dB", "'0.5 dB'"), ("the gain stays at 10 dB", "'10 dB'"),
    (r"G is $1.37\,\mathrm{dB}$.", "'1.37 dB'"), (r"G is 1.37 $\text{dB}$.", "'1.37 dB'"), (r"a 1.37-dB gain", "'1.37 dB'"),
    (r"G is 1.37\,dB", "'1.37 dB'"), (r"G is 1.37~dB", "'1.37 dB'"), (r"G is $1.37$~dB", "'1.37 dB'"),
    ("from 0.41 to 1.37 dB", "'0.41 dB'"), ("from 1 to 3 dB", "'1 dB'"), ("0.41--1.37 dB", "'0.41 dB'"),
    ("0.41, 0.52 and 1.37 dB", "'0.52 dB'"), ("SSIM rises to 0.913", "'0.913'"), ("LPIPS falls to 0.214.", "'0.214'"),
    ("10,758,191 weights", "'10,758,191'"), (r"10{,}758{,}191 weights", "'10,758,191'"), ("about 66 times more", "'66 ×'"),
    (r"1.6$\times$ faster", "'1.6 ×'"), ("a 3-fold gain", "'3 ×'"), ("two dB lost", "'two dB'"), (r"12\,\% more", "'12 %'"),
    (r"\csname GainAdjConstAwgnCSixteenTen\endcsname", "\\csname"), (r"\the\numexpr 137/100\relax", "\\numexpr"),
    (r"\GainAdjConstAwgnCSixteenEleven~dB", "fails the claim rule"),
    (r"\GainAdjConstAwgnCSixteenElevenSeedZero~dB", "fails the claim rule"),
    (r"\FailedClaim{GainAdjConstAwgnCSixteenTen}", "not a claim that fails the rule"),
    (r"\PsnrJpegCapacityCSixteenTen", "missing in claims.json"), (r"\GainAdjConstAwgnCNineTen", "not in report/numbers.tex"),
    (r"\renewcommand{\ClaimFailMark}{}", "by hand"), (r"\newcommand{\GainAdjBlindAwgnCEightTen}{2.00}", "by hand"),
    (r"\input{../results/x}", "outside report/"), (r"\pgfplotstableread{x.csv}\table", "\\pgfplotstableread"),
    (r"\addplot coordinates {(1,2)};", "\\addplot"), (r"\includegraphics{../smoke/figures/a.pdf}", "refers to smoke/"),
    ("SMOKE values", "SMOKE"), ("Sec. 4 gives 1.2 more", "'1.2'"), ("at a target p 0.013", "'0.013'"),
    ("Table 2 has 1.37 dB", "'1.37 dB'"), (r"\LitTODO{xu2022wireless: 1.37 dB}", "'1.37 dB'"),
    (r"\LitTODO{x 2022}", "'2022'"), (r"\providecommand{\mygain}{1.37}", "holds a number"),
    (r"\providecommand{\FailedClaim}[1]{x}", "by hand"),
    # the hidden value of a claim
    (r"\csuse{claimfail@GainAdjConstAwgnCSixteenEleven}~dB", "\\csuse"),
    (r"\UseName{claimdraws@GainAdjConstAwgnCSixteenEleven}", "claimdraws@"),
    (r"\ifcsname claimfail@GainAdjConstAwgnCSixteenEleven\endcsname\lastnamedcs\fi", "\\ifcsname"),
    (r"\expandafter\show\FailedClaim{GainAdjConstAwgnCSixteenEleven}", "\\expandafter"),
    # whole numbers, units, trusted contexts
    ("The network has 143444 weights.", "'143444'"), (r"The network has 143\,444 weights.", "'143'"),
    ("adj reaches a PSNR of 27 at high SNR.", "'27'"), ("ADJSCC trains for 1280 epochs.", "'1280'"),
    ("G is 2 dBs.", "'2 dB'"), (r"G is 12\textpercent{} higher.", "'12 %'"), ("about 164 thousand weights", "'164 thousand'"),
    ("so $k = 512$ symbols", "'512'"), ("G > L at 9 of 11 SNRs.", "'9'"), ("782 batches per epoch", "'782'"),
    ("adj saves 3 dB SNR over const.", "'3 dB'"), ("adj matches const at an SNR of 3 dB lower.", "'3 dB'"),
    ("the gain at an SNR of 10 dB is small", "'10 dB'"), ("the loss equals an offset of 2 dB.", "'2 dB'"),
    ("the outage target p. 0.013 is met.", "'0.013'"), ("SSIM on line 0.913.", "'0.913'"),
    # numbers split or glued (the PDF text check of a final build sees the rest)
    ("G is 1%\n.37~dB.", "'1' is typed"), (r"G is 1\relax.37~dB.", "'1' is typed"), (r"G is 1\/.37~dB.", "'1' is typed"),
    (r"G is 1\hspace{0pt}.37~dB.", "'1' is typed"), (r"G is\quad2~dB.", "'2 dB'"), (r"G is 2\relax~dB.", "'2 dB'"),
    (r"G is 2\hspace{0.2em}dB.", "'2 dB'"), (r"G is \char49.39~dB.", "\\char"), ("\\newcommand{\\pt}{.}G is 1\\pt37~dB.", "'1' is"),
    (r"G is $\frac{137}{100}$~dB.", "'137'"), (r"G is $\tfrac12$~dB.", "'12 dB'"), (r"G is \SI{1.37e0}{dB}.", "'1.37e0 dB'"),
    (r"G is \num{137e-2}~dB.", "'137e-2"),
    # text that prints
    (r"As in \cite[a gain of 1.37~dB]{x}.", "'1.37 dB'"), (r"See \url{1.37 dB}.", "'1.37 dB'"),
    ("\\begin{tikzpicture}\\node[label=above:{1.37 dB}] at (0,0) {};\\end{tikzpicture}", "TikZ option"),
    (r"\verb|%| G is 1.37 dB.", "\\verb"), (r"\begin{verbatim}G is 1.37 dB\end{verbatim}", "verbatim environment"),
    # files a document reads or shows
    (r"\InputIfFileExists{../smoke/claims/report/numbers}{}{}", "outside report/"), (r"\input{refs.bbl}", ".bbl"),
    (r"\input{nothere}", "does not exist"), (r"\input nothere", "does not exist"),
    (r"\usepackage{../smoke/quiet}", "outside report/"), (r"\graphicspath{{../smoke/}}", "\\graphicspath"),
    (r"\includegraphics{hand_table.pdf}", "no such file"),
    (r"\includegraphics{../../jscc-guards2/figures/v1_awgn.pdf}", "no such file"),
]
GOOD = ("\\input{numbers}\\input{litnumbers}\n"
        "Trained from 0 to 20~dB in 2~dB steps, and $-5$ to 20~dB for V1 on CIFAR-10, $U(-0.5, 0.5)$~dB.\n"
        "At an SNR of 10~dB, G is \\GainAdjConstAwgnCSixteenTen~dB (seeds \\GainAdjConstAwgnCSixteenTenSeedZero, "
        "\\GainAdjConstAwgnCSixteenTenSeedOne{} and \\GainAdjConstAwgnCSixteenTenSeedTwo~dB). At an SNR of 11~dB: "
        "\\FailedClaim{GainAdjConstAwgnCSixteenEleven}~dB, seed one \\FailedClaim{GainAdjConstAwgnCSixteenElevenSeedOne}.\n"
        "\\begin{tabular}{p{2.5cm}c} G & \\GainMinusLossCSixteenNFourTen \\\\ \\end{tabular} % 9.9 dB\n"
        "\\includegraphics[width=0.48\\linewidth]{../figures/a.pdf}\\vspace{1.5em}\\renewcommand{\\arraystretch}{1.2}\n"
        "Pilots: N = 64 is 25\\,\\% of k. The ADJSCC paper trains for 1,280 epochs.\n"
        "As in~\\cite[Sec.~4.2]{x} and Sec.~4.2 of the paper, pp.~1555--1559, Table~III and line 45. Xu et al.~(2022) "
        "and the 2019~\\cite{x} paper, see \\url{https://example.org/v1.2/a}. \\LitTODO{xu2022wireless: number of epochs}\n"
        "\\begin{tikzpicture}[scale=0.8, line width=1pt]\\node[blue!50, minimum width=2cm] at (0,1.5) {adj};"
        "\\end{tikzpicture}\n"
        "\\newcommand{\\LitTODO}[1]{\\textcolor{red}{[Lit TODO: #1]}}\\LitTODO{the epochs of ADJSCC}\n"
        "\\newcommand{\\ResultTODO}[1]{\\fcolorbox{red}{red!6}{\\parbox{\\dimexpr\\linewidth-2\\fboxsep-2\\fboxrule\\relax}"
        "{\\footnotesize #1}}}\n")
HTML_GOOD = ('<style>p{width:50%}</style><p style="width:3.5%">G is <span data-claim="GainAdjConstAwgnCSixteenTen">1.07'
             '</span>&nbsp;dB, <b data-claim="GainAdjConstAwgnCSixteenEleven">0.13 (fails the claim rule)</b>; '
             'from 0 to 20&nbsp;dB</p><img src="../figures/a.pdf"><script>var on = true;</script>')
HTML_ATTACKS = [('<p>G is 1.07 dB</p>', "'1.07 dB'"), ('<p data-claim="GainAdjConstAwgnCSixteenTen">1.10</p>', "1.10"),
                ('<p data-claim="GainAdjConstAwgnCSixteenEleven">0.13</p>', "generated value"),
                ('<p data-claim="PsnrJpegCapacityCSixteenTen">20.00</p>', "is missing"),
                ('<p data-claim="GainAdjConstAwgnCSixteenTen"><b>1.07</b></p>', "plain text"),
                ('<img alt="a gain of 1.2 dB">', "'1.2 dB'"), ("<script>el.textContent = '1.2 dB';</script>", "'1.2 dB'"),
                ('<p>SSIM 0.913</p>', "'0.913'"), ('<p>12&#8201;%</p>', "'12 %'"), ('<p>1.37&minus;dB</p>', "'1.37 dB'"),
                # more cases
                ("<p>G is 1<span></span>.37 dB</p>", "'1' is typed"), ("<p>G is 1&ZeroWidthSpace;.37 dB</p>", "'1' is typed"),
                ("<p id=g></p><script>g.textContent = (1.37).toFixed(2) + ' dB';</script>", "in script code"),
                ("<script>var g = 137/100; el.textContent = g + ' dB';</script>", "in script code"),
                ("<script>fetch('../generated/numbers.json').then(r => r.json());</script>", "loads data"),
                ('<style>.g::after{content: attr(data-v)}</style><p class="g" data-v="x"></p>', "loads data"),
                ("<p>adj reaches a PSNR of 27.</p>", "'27'"), ("<p>adj saves 3 dB SNR.</p>", "'3 dB'"),
                ('<img src="../smoke/figures/v1_awgn.png">', "refers to smoke/"), ('<img src="fig.png">', "no such file"),
                ('<script src="https://cdn.example.org/x.js"></script>', "only a script under")]


def _number_root(tmp):
    root = _checkout(tmp)
    (root / "report").mkdir(exist_ok=True)
    (root / "slides").mkdir(exist_ok=True)
    _fake_results(root / "results")
    _fake_figure(root, "a.pdf")
    return root


def _fake_figure(root, name, data=b"%PDF-1.4 a figure\n", check="final"):
    """figures/<name> with its row in figures/MANIFEST.tsv (the columns of checks/check_figures.py)."""
    import hashlib
    cf = _module("checks/check_figures.py", "check_figures")
    (root / "figures").mkdir(exist_ok=True)
    (root / "figures" / name).write_bytes(data)
    man = root / "figures" / "MANIFEST.tsv"
    lines = man.read_text().splitlines() if man.exists() else ["\t".join(cf.COLUMNS)]
    lines = [line for line in lines if not line.startswith(name + "\t")]
    lines.append("\t".join((name, hashlib.sha256(data).hexdigest(), "results/V1/a.csv=0", "HEAD", "results", check)))
    man.write_text("\n".join(lines) + "\n")


@test
def number_check_catches_every_form():
    cn = _module("checks/check_numbers.py", "check_numbers")
    allow = ROOT / "checks" / "literal_allowlist.txt"
    with tempfile.TemporaryDirectory() as tmp:
        root = _number_root(tmp)
        (root / "report" / "main.tex").write_text(GOOD)
        (root / "slides" / "index.html").write_text(HTML_GOOD)
        assert any("not in report/numbers.tex" in f for f in cn.check(root, allow))
        _main_claims(root)
        assert cn.check(root, allow) == [], cn.check(root, allow)
        # one file per attack, one check run: each file must fail with its own message
        for i, (line, _) in enumerate(ATTACKS):
            (root / "report" / f"attack{i:02d}.tex").write_text(GOOD.splitlines()[0] + "\n" + line + "\n")
        for i, (line, _) in enumerate(HTML_ATTACKS):
            (root / "slides" / f"attack{i:02d}.html").write_text(line)
        fails = cn.check(root, allow)
        for folder, suffix, attacks in (("report", "tex", ATTACKS), ("slides", "html", HTML_ATTACKS)):
            for i, (line, part) in enumerate(attacks):
                mine = [f for f in fails if f.startswith(f"{folder}/attack{i:02d}.{suffix}")]
                assert any(part in f for f in mine), (line, mine)
                (root / folder / f"attack{i:02d}.{suffix}").unlink()
        assert not [f for f in fails if not f.startswith(("report/attack", "slides/attack"))], fails
        assert cn.check(root, allow) == []
        # generated files are regenerated and compared, never trusted
        for path, old, new in (("report/numbers.tex", "{1.07}", "{1.10}"),
                               ("generated/numbers.json", '"text": "1.07"', '"text": "1.10"'),
                               ("results/claims.json", '"tex": "1.07"', '"tex": "1.10"')):
            text = (root / path).read_text()
            assert old in text, (path, old)
            (root / path).write_text(text.replace(old, new))
            assert any("differs" in f for f in cn.check(root, allow)), path
            (root / path).write_text(text)
        (root / "generated" / "extra.html").write_text("<p>hello</p>")
        (root / "slides" / "generated").mkdir()
        (root / "slides" / "generated" / "numbers.json").write_text("{}")
        text = "\n".join(cn.check(root, allow))
        assert "generated/extra.html: no generator" in text and "slides/generated/numbers.json differs" in text
        (root / "generated" / "extra.html").unlink()
        shutil.rmtree(root / "slides" / "generated")
        (root / "results" / "V1" / "awgn_c16_adj_s0.csv").unlink()
        assert cn.check(root, allow) == ["claims.json differs from the result CSV files in "
                                         f"{root / 'results'}: run scripts/claims.py"]
        _fake_results(root / "results")
        # the allowlist: every entry needs a specific context, a reason and a real quote
        bad = Path(tmp) / "allow.txt"
        bad.write_text('2 dB | 2 dB | step\n2 dB | .*2 dB | step\n2 dB | in 2 dB steps\n'
                       '0 dB | from 0 to 20 dB | lowest, PLAN.md: "not a quote of the plan"\n'
                       '7 dB | trained at 1 dB | wrong number\n')
        text = "\n".join(cn.check(root, bad))
        for part in ("matches a bare result sentence", "open wildcard", "needs three fields", "is not in PLAN.md",
                     "must contain the number '7'"):
            assert part in text, (part, text)


@test
def number_check_reads_every_file_a_document_uses():
    """Every file under report/, poster/ and slides/ is read whatever its suffix; a figure must be a
    file of figures/ with a matching MANIFEST.tsv row; report/build/ and references to smoke/ fail."""
    cn = _module("checks/check_numbers.py", "check_numbers")
    allow = ROOT / "checks" / "literal_allowlist.txt"
    with tempfile.TemporaryDirectory() as tmp:
        root = _number_root(tmp)
        main = root / "report" / "main.tex"
        main.write_text("\\input{numbers}\\includegraphics{../figures/a.pdf}\n")
        _main_claims(root)
        assert cn.check(root, allow) == [], cn.check(root, allow)
        _fake_figure(root, "b.png", b"\x89PNG a figure")
        cases = [  # (path, content, text of the main document or None, a part of the expected failure)
            ("report/vals.txt", "G is 1.37 dB.\n", "\\input{vals.txt}", "report/vals.txt:1: '1.37 dB'"),
            ("report/build/evil.tex", "G is 1.37 dB.\n", "\\input{build/evil}", "report/build/: build outputs"),
            ("report/mine.sty", "\\newcommand{\\mygain}{1.37}\n", "\\usepackage{mine}G is \\mygain~dB.",
             "report/mine.sty:1: \\mygain holds a number"),
            ("report/quiet.sty", "\\AtBeginDocument{\\renewcommand{\\SmokeValue}[1]{#1}}\n", "\\usepackage{quiet}",
             "\\SmokeValue by hand"),
            ("report/refs.bbl", "\\begin{thebibliography}{1}\\bibitem{h} Hand-made, 2.5 dB.\\end{thebibliography}\n",
             None, "report/refs.bbl:1: '2.5 dB'"),
            ("report/notes.csv", "snr,gain\n10,1.37\n", None, "report/notes.csv:2: '1.37'"),
            ("report/s.bst", '% a "4" in a comment\nFUNCTION{v} { "1.14" }\nFUNCTION{d} { "2015/08/26" "0" }\n'
             'FUNCTION{g} { "a gain of 1.37 dB" write$ }\n', None, "report/s.bst:4: '1.37 dB'"),
            ("report/x.dat", b"\xff\xfe\x00binary", None, "not UTF-8 text"),
            ("report/fig_v1.png", b"\x89PNG a smoke figure", "\\includegraphics{fig_v1.png}", "not under figures/"),
            ("figures/c.pdf", b"%PDF not drawn by figures.py", "\\includegraphics{../figures/c.pdf}",
             "no row in figures/MANIFEST.tsv"),
            ("figures/a.pdf", b"%PDF-1.4 edited by hand\n", None, "sha256 differs from figures/MANIFEST.tsv"),
            ("slides/p.md", "![fig](../smoke/figures/v1_awgn.png)\n", None, "slides/p.md:1: refers to smoke/"),
            ("slides/q.md", "![fig](../figures/b.png) and ![fig](nothere.png)\n", None, "nothere.png: no such file"),
            ("slides/r.html", '<p style="background: url(../figures/z.png)">x</p>', None, "z.png: no such file"),
            ("slides/s.js", "var g = 1.37;\n", None, "slides/s.js: '1.37' in script code"),
            ("poster/p.tex", "\\input{../report/part}\n", None, "does not exist"),
        ]
        for path, content, doc, part in cases:
            f = root / path
            f.parent.mkdir(parents=True, exist_ok=True)
            old = f.read_bytes() if f.exists() else None
            (f.write_bytes if isinstance(content, bytes) else f.write_text)(content)
            if doc is not None:
                main.write_text("\\input{numbers}" + doc + "\n")
            fails = cn.check(root, allow)
            assert any(part in x for x in fails), (path, part, fails)
            if old is None:
                f.unlink()
            else:
                f.write_bytes(old)
            main.write_text("\\input{numbers}\\includegraphics{../figures/a.pdf}\n")
            if path.startswith("report/build/"):
                shutil.rmtree(root / "report" / "build")
        assert cn.check(root, allow) == [], cn.check(root, allow)
        # the figures a document shows may be deleted only with the document's reference
        (root / "figures" / "a.pdf").unlink()
        assert any("a.pdf: no such file" in x for x in cn.check(root, allow))


@test
def generated_numbers_round_half_up():
    """One rounding rule for numbers.tex and design.tex: decimal, half up."""
    claims, dn = _script("claims"), _script("design_numbers")
    for value, text in ((3.125, "3.13"), (2.675, "2.68"), (-2.675, "-2.68"), (0.125, "0.13"), (1.005, "1.01"),
                        (2.665, "2.67"), (0.5500000000000007, "0.55"), (-0.004, "-0.00")):
        assert claims.fixed(value, 2) == text, (value, claims.fixed(value, 2))
    assert (format(3.125, ".2f"), format(2.675, ".2f")) == ("3.12", "2.67")  # what the old rule printed
    assert claims.tex_value(3.125, 2) == "3.13" and claims.tex_value(-2.675, 2) == r"\ensuremath{-}2.68"
    assert claims.tex_value(-0.004, 2) == "0.00" and claims.fixed(12.5, 0) == "13" and claims.trimmed(25.0) == "25"
    assert Path(dn.fixed.__code__.co_filename).name == "claims.py" and dn.trim(3.125) == "3.13" and dn.trim(0.1953125) == "0.2"
    text = dn.design_tex()
    assert "\\DesignPilotShareNEightCEight}{3.13}" in text and "\\DesignPilotShareNSixteenCSixteen}{3.13}" in text


@test
def design_numbers_come_from_the_code():
    """report/design.tex, recomputed here by other routes, tied to the values of the design (2.51, 0.57, 2.31 dB, 25 %)."""
    from fractions import Fraction
    from scipy import stats
    from jscc.experiments import CS, PILOTS
    dn = _script("design_numbers")
    text = dn.design_tex()
    vals = dict(re.findall(r"\\newcommand\{\\(Design\w+)\}\{([^}]*)\}", text))
    assert len(vals) == len(text.splitlines()) - 1 and all("}   % " in line for line in text.splitlines()[1:])
    for c in CS:
        for attention, tag in ((False, ""), (True, "Af")):
            n = sum(v.numel() for v in DeepJSCC(c=c, attention=attention).state_dict().values())
            assert vals[f"DesignWeights{tag}C{dn.word(c)}"] == f"{n:,}"
        k = c * dn.CIFAR10_SIDE ** 2 // 32  # the k of the DeepJSCC docstring: c H W / 32
        assert vals[f"DesignSymbolsC{dn.word(c)}"] == str(k)
        for n in PILOTS:  # exact fraction, rounded half up to 2 decimals by hand, trailing zeros dropped
            hundredths = math.floor(Fraction(100 * n, k) * 100 + Fraction(1, 2))
            share = f"{hundredths // 100}.{hundredths % 100:02d}".rstrip("0").rstrip(".")
            assert vals[f"DesignPilotShareN{dn.word(n)}C{dn.word(c)}"] == share, (n, c, share)
    for n in PILOTS:  # moments by numerical integration over Gamma(N, 1), not by the digamma formula
        g = stats.gamma(n)
        mean = g.expect(lambda x: -10 * math.log10(x / n))
        sd = math.sqrt(g.expect(lambda x: (-10 * math.log10(x / n) - mean) ** 2))
        assert vals[f"DesignPilotBiasN{dn.word(n)}"] == f"{mean:.2f}", (n, mean)
        assert vals[f"DesignPilotSpreadN{dn.word(n)}"] == f"{sd:.2f}", (n, sd)
    k = 256
    y = torch.full((1, 2 * k), math.sqrt(0.5), dtype=torch.float64)  # |y|^2 / k = P = 1: no noise at all
    est, floored = snrlib.energy_snr_db(y)
    assert bool(floored) and vals["DesignEnergyCapDb"] == dn.trim(float(est))
    assert (vals["DesignPilotBiasNOne"], vals["DesignPilotBiasNFour"], vals["DesignPilotSpreadNFour"],
            vals["DesignPilotShareNSixtyFourCEight"]) == ("2.51", "0.57", "2.31", "25")
    assert (vals["DesignSymbolsCSixteen"], vals["DesignSymbolsCEight"]) == ("512", "256")
    # check_numbers takes the macros as generated, and only from report/design.tex
    cn = _module("checks/check_numbers.py", "check_numbers")
    allow = ROOT / "checks" / "literal_allowlist.txt"
    with tempfile.TemporaryDirectory() as tmp:
        root = _number_root(tmp)
        main = root / "report" / "main.tex"
        main.write_text("\\input{design}With attention the network has \\DesignWeightsAfCSixteen{} weights.\n")
        assert any("DesignWeightsAfCSixteen is not in report/design.tex" in f for f in cn.check(root, allow))
        (root / "report" / "design.tex").write_text(text)
        assert cn.check(root, allow) == [], cn.check(root, allow)
        (root / "report" / "design.tex").write_text(text.replace("{163,900}", "{163,901}"))
        assert any("design.tex differs from the code" in f for f in cn.check(root, allow))
        (root / "report" / "design.tex").write_text(text)
        for line, part in (("\\DesignNope", "not in report/design.tex"),
                           ("\\renewcommand{\\DesignEnergyCapDb}{50}", "by hand"),
                           ("\\newcommand{\\DesignMine}{x}", "by hand")):
            main.write_text(line + "\n")
            assert any(part in f for f in cn.check(root, allow)), line


@test
def literature_numbers_and_citations():
    claims, cc = _script("claims"), _module("checks/check_citations.py", "check_citations")
    with tempfile.TemporaryDirectory() as tmp:
        root = _checkout(tmp)
        (root / "literature").mkdir()
        (root / "report").mkdir()
        bib = root / "literature" / "refs.bib"
        bib.write_text("@article{good, title={A}, note={VERIFIED (Crossref), checked 2026-12-08}}\n"
                       "@article{part, title={B}, note={PARTLY: metadata only}}\n"
                       "@article{nope, title={C}, note={NOT VERIFIED}}\n@misc{bare, title={D}}\n")
        tsv = root / "literature" / "lit_claims.tsv"
        cols = "key\tclaim_id\tvalue\tunit\tlocation\tquote\tstatus\tchecked\n"
        tsv.write_text(cols + "good\tFixEpochs\t1,280\tepochs\tSec. V\tfixture sentence\tCONFIRMED\t2026-12-08\n"
                       "good\tFixRead\t25.1\tdB\tFig. 9\tfixture\tPLOT-READ\t2026-12-08\n"
                       "good\tFixNeg\t\u22125\tdB\tSec. 4\tfixture\tCONFIRMED\t2026-12-08\n"
                       "good\tFixRate\t1/6\tk/n\tSec. 4\tfixture\tCONFIRMED\t2026-12-08\n"
                       "part\tFixPart\t0.3\tdB\tFig. 10\tfixture\tCONFIRMED\t2026-12-08\n"
                       "nope\tFixNope\t0.4\tdB\tFig. 1\tfixture\tCONFIRMED\t2026-12-08\n"
                       "good\tFixOpen\t0.5\tdB\tFig. 2\tfixture\tUNCHECKED\t\n")
        rows = claims.read_lit(tsv)
        lit = claims.litnumbers_tex(rows)
        assert r"\newcommand{\LitFixEpochs}{1,280}" in lit and r"\newcommand{\LitFixRead}{about~25.1}" in lit
        assert r"\newcommand{\LitFixNeg}{\ensuremath{-}5}" in lit and r"\newcommand{\LitFixOpen}{\LitMissing{FixOpen}}" in lit
        assert claims.lit_entries(rows)["LitFixRead"]["text"] == "about 25.1"
        assert r"\newcommand{\LitFixRate}{1/6}" in lit
        (root / "report" / "litnumbers.tex").write_text(lit)
        main = root / "report" / "main.tex"
        main.write_text("\\input{litnumbers}As in \\cite{good}, \\LitFixRead~dB, \\LitFixEpochs{} epochs.\n"
                        "\\bibliography{../literature/refs}\n")
        fails, warns = cc.check(root, bib)
        assert fails == [] and warns == [], (fails, warns)
        for line, part in (("\\cite{part}", "PARTLY"), ("\\LitFixPart", "PARTLY"), ("\\LitTODO{x}", "LitTODO marker")):
            main.write_text(line)
            fails, warns = cc.check(root, bib)
            assert fails == [] and any(part in w for w in warns), (line, fails, warns)
        for line, part in (("\\cite{good,missing}", "'missing' is not in refs.bib"), ("\\citep[p. 3]{nope}", "not VERIFIED"),
                           ("\\cite{bare}", "not VERIFIED"), ("\\nocite{*}", "every entry"),
                           ("\\begin{thebibliography}{1}\\bibitem{x} X.\\end{thebibliography}", "hand-made"),
                           ("\\bibliography{other}", "is not"), ("\\LitFixNope", "not VERIFIED"),
                           ("\\LitFixOpen", "status 'UNCHECKED'"), ("\\LitUnknown", "not a row"),
                           ("\\textcite{nope}", "not VERIFIED")):
            main.write_text(line)
            fails, _ = cc.check(root, bib)
            assert any(part in f for f in fails), (line, fails)
        main.write_text("ok")
        (root / "report" / "litnumbers.tex").write_text(lit.replace("about~25.1", "25.1"))
        assert any("litnumbers.tex differs" in f for f in cc.check(root, bib)[0])
        tsv.write_text(cols + "good\tFix2\t1\tdB\tx\tq\tCONFIRMED\t\n")
        _refused(lambda: claims.read_lit(tsv), "letters only")
        tsv.write_text(cols + "good\tFixA\tabout 1\tdB\tx\tq\tCONFIRMED\t\n")
        _refused(lambda: claims.read_lit(tsv), "not one number")
        tsv.write_text(cols + "good\tFixB\t1/6/2\tk/n\tx\tq\tCONFIRMED\t\n")
        _refused(lambda: claims.read_lit(tsv), "not one number")
        tsv.write_text(cols + "good\tTODO\t1\tdB\tx\tq\tCONFIRMED\t\n")
        _refused(lambda: claims.read_lit(tsv), "reserved")


@test
def smoke_values_cannot_reach_main_outputs():
    figures = _script("figures")
    cn = _module("checks/check_numbers.py", "check_numbers")
    with tempfile.TemporaryDirectory() as tmp:
        ck = _number_root(tmp)
        smoke = ck / "smoke" / "results"
        _fake_results(smoke)
        claims = _script("claims")
        claims.ROOT = figures.ROOT = ck
        figures.claims.ROOT = ck
        before = sorted((p.name, p.read_bytes()) for p in (ck / "figures").iterdir())  # the setup's figure
        _refused(lambda: claims.main(["--results", str(smoke)]), "is not the main results/")
        for out in ("report", "generated/x", "results/smoke", "figures", "poster", "slides", ".", "smoke/.."):
            _refused(lambda: claims.main(["--results", str(smoke), "--out", str(ck / out)]), "main folder")
        _refused(lambda: claims.main(["--seeds", "0"]), "--seeds")
        _refused(lambda: claims.main(["--out", str(ck / "smoke" / "x")]), "--out")
        _refused(lambda: figures.main(["--results", str(smoke)]), "is not the main results/")
        for out in ("figures", "."):
            _refused(lambda: figures.main(["--results", str(smoke), "--out", str(ck / out)]), "main folder")
        _refused(lambda: figures.main(["--results", str(ck / "results"), "--seeds", "0"]), "--seeds")
        assert not any((ck / d).exists() for d in ("report/numbers.tex", "generated", "results/claims.json"))
        assert sorted((p.name, p.read_bytes()) for p in (ck / "figures").iterdir()) == before
        claims.main(["--results", str(smoke), "--out", str(ck / "smoke" / "claims")])
        tex = (ck / "smoke" / "claims" / "report" / "numbers.tex").read_text()
        assert "% SMOKE: from" in tex and r"\newcommand{\GainAdjConstAwgnCSixteenTen}{\SmokeValue{1.07}}" in tex
        # copying the smoke outputs into the main places fails the number check
        (ck / "report" / "main.tex").write_text("\\input{numbers}G is \\GainAdjConstAwgnCSixteenTen~dB.\n")
        shutil.copy(ck / "smoke" / "claims" / "report" / "numbers.tex", ck / "report" / "numbers.tex")
        shutil.copy(ck / "smoke" / "claims" / "claims.json", ck / "results" / "claims.json")
        text = "\n".join(cn.check(ck, ROOT / "checks" / "literal_allowlist.txt"))
        assert "written from test results" in text and "numbers.tex differs" in text, text
        (ck / "report" / "main.tex").write_text("G is 1.07\\textsuperscript{SMOKE}~dB.\n")
        assert any("SMOKE" in f for f in cn.check(ck, ROOT / "checks" / "literal_allowlist.txt"))


@test
def figures_use_one_row_per_seed_and_a_manifest():
    import json
    figures, cf = _script("figures"), _module("checks/check_figures.py", "check_figures")
    head = _head()
    with tempfile.TemporaryDirectory() as tmp:
        ck = _checkout(Path(tmp) / "ck")
        (ck / ".git").write_text(f"gitdir: {_gitdir()}\n")
        res = ck / "results"
        _fake_rayleigh(res)
        figures.ROOT = figures.claims.ROOT = ck
        figures.git = lambda *a, root=None: type("R", (), {"stdout": head if a[0] == "rev-parse" else "",
                                                             "returncode": 0})()
        # for submission only after check_results --final passes (here: no runs/, so it fails)
        _refused(lambda: figures.main(["--only", "v1_rayleigh"]), "check_results.py --final", "--draft")
        assert not (ck / "figures").exists()
        figures.main(["--only", "v1_rayleigh", "--draft"])
        draft = figures.read_manifest(ck / "figures" / "MANIFEST.tsv")["v1_rayleigh.pdf"]
        assert draft["check"] == "draft" and cf.check(ck) == [] and any("draft figure" in f for f in cf.check(ck, True))
        draft_pdf = (ck / "figures" / "v1_rayleigh.pdf").read_bytes()
        # a draft file carries the marker, so a manifest row edited from draft to final does not make it final
        for suffix in ("pdf", "png"):
            assert cf.DRAFT_MARKER in (ck / "figures" / f"v1_rayleigh.{suffix}").read_bytes(), suffix
        man_path = ck / "figures" / "MANIFEST.tsv"
        draft_manifest = man_path.read_text()
        man_path.write_text(draft_manifest.replace("\tdraft", "\tfinal"))
        assert "\tfinal" in man_path.read_text() and any("drawn as a draft" in f for f in cf.check(ck)), cf.check(ck)
        assert any("drawn as a draft" in f for f in cf.check(ck, True))
        man_path.write_text(draft_manifest)
        _refused(lambda: figures.main(["--results", str(Path(tmp) / "other"), "--out", str(Path(tmp) / "t"), "--draft"]),
                 "--draft is for the main")
        figures.final_check = lambda results: []  # as if every run and baseline were complete and checked
        figures.main(["--only", "v1_rayleigh"])
        assert (ck / "figures" / "v1_rayleigh.pdf").read_bytes() != draft_pdf  # the DRAFT mark is gone
        man = figures.read_manifest(ck / "figures" / "MANIFEST.tsv")
        assert set(man) == {"v1_rayleigh.pdf", "v1_rayleigh.png"}
        row = man["v1_rayleigh.pdf"]
        assert row["results"] == "results" and row["git_commit"] == head and row["inputs"].count(";") == 23
        assert row["check"] == "final" and cf.check(ck, True) == []
        assert cf.DRAFT_MARKER not in (ck / "figures" / "v1_rayleigh.png").read_bytes()
        assert cf.check(ck) == [], cf.check(ck)
        first = (ck / "figures" / "v1_rayleigh.pdf").read_bytes()
        figures.main(["--only", "v1_rayleigh"])
        assert (ck / "figures" / "v1_rayleigh.pdf").read_bytes() == first, "the PDF is not reproducible"
        pdf = ck / "figures" / "v1_rayleigh.pdf"
        pdf.write_bytes(first + b"\n")
        assert any("sha256 differs" in f for f in cf.check(ck))
        pdf.write_bytes(first)
        (ck / "figures" / "extra.png").write_bytes(b"x")
        assert any("extra.png: no row" in f for f in cf.check(ck))
        (ck / "figures" / "extra.png").unlink()
        csv_file = res / "V1" / "rayleigh_c8_inst_s2.csv"
        good = csv_file.read_text()
        csv_file.write_text(good.replace("15.0,", "15.5,", 1) if "15.0," in good else good + "\n")
        assert any("changed since the figure was drawn" in f for f in cf.check(ck))
        csv_file.write_text(good)
        man_text = (ck / "figures" / "MANIFEST.tsv").read_text()
        (ck / "figures" / "MANIFEST.tsv").write_text(man_text.replace(f"\t{head}\tresults\t", f"\t{head}\tsmoke/results\t"))
        assert any("not the main results/" in f for f in cf.check(ck))
        (ck / "figures" / "MANIFEST.tsv").write_text(man_text)
        # the row rule: a duplicate row or a missing seed stops the figure, nothing is averaged over what exists
        lines = csv_file.read_text().splitlines()
        csv_file.write_text("\n".join(lines + [lines[1]]) + "\n")
        _refused(lambda: figures.main(["--only", "v1_rayleigh"]), "not drawn")
        csv_file.unlink()
        _refused(lambda: figures.main(["--only", "v1_rayleigh"]), "not drawn")
        assert pdf.read_bytes() == first
        # a test run: --seeds only outside main, SMOKE mark, its own manifest
        smoke = Path(tmp) / "smoke"
        _fake_rayleigh(smoke / "results", seeds=(0,))
        figures.main(["--results", str(smoke / "results"), "--out", str(smoke / "figures"), "--seeds", "0",
                      "--only", "v1_rayleigh"])
        man = figures.read_manifest(smoke / "figures" / "MANIFEST.tsv")
        assert man["v1_rayleigh.png"]["results"] == (smoke / "results").as_posix() and man["v1_rayleigh.png"]["check"] == "test"
        assert (smoke / "figures" / "v1_rayleigh.pdf").read_bytes() != first
        _ = json


def _gitdir():
    import subprocess
    return subprocess.run(["git", "rev-parse", "--absolute-git-dir"], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()


@test
def baseline_rows_match_the_code_grids():
    cr = _module("checks/check_results.py", "check_results")
    exp7, exp8 = cr.baseline_grids()
    v7 = []
    for c, s, scheme, p in sorted(exp7):
        v7.append(dict(c=int(c), snr_db=s, scheme=scheme, p_target=p, psnr=20 + s / 10 + (0.5 if p == "" else float(p))))
    for c, s in {(r["c"], r["snr_db"]) for r in v7}:
        best = next(r for r in v7 if r["c"] == c and r["snr_db"] == s and r["p_target"] == "0.01")
        best["scheme"] = "fbl_chosen"
    chosen = {(float(r["c"]), float(r["snr_db"])): r["psnr"] for r in v7 if r["scheme"] == "fbl_chosen"}
    v8 = [dict(c=int(c), snr_db=s, source=src, psnr=chosen[(c, s)] if src == "offset:+0"
               else 10 + (int(src.split(":")[1]) if src.startswith("pilot") else 0)) for c, s, src in sorted(exp8)]
    as_csv = lambda rows: [{k: str(v) for k, v in r.items()} for r in rows]  # noqa: E731
    fails, warns = [], []
    cr.check_baselines({"V7": as_csv(v7), "V8": as_csv(v8)}, fails, warns)
    assert fails == [] and warns == [], (fails, warns)
    assert len(v7) == 2 * 26 * 5 and len(v8) == 2 * 11 * 16
    for name, change, part in (
            ("V7", lambda r: r[:-1], "1 missing"), ("V7", lambda r: r + r[:1], "duplicate"),
            ("V8", lambda r: r[1:], "1 missing"), ("V8", lambda r: r + [dict(r[0], source="offset:+5")], "1 extra"),
            ("V8", lambda r: [dict(x, psnr=x["psnr"] + 1e-9) if x["source"] == "offset:+0" else x for x in r],
             "differs from V7 fbl_chosen")):
        rows = {"V7": v7, "V8": v8}
        rows[name] = change(rows[name])
        fails, warns = [], []
        cr.check_baselines({k: as_csv(v) for k, v in rows.items()}, fails, warns)
        assert any(part in f for f in fails), (name, part, fails)
    bent = [dict(x, psnr=x["psnr"] - 60) if x["source"] == "pilot:64" else x for x in v8]
    fails, warns = [], []
    cr.check_baselines({"V7": as_csv(v7), "V8": as_csv(bent)}, fails, warns)
    assert fails == [] and len(warns) == 2 * 11 and "falls with more pilots" in warns[0], (fails, warns[:2])


@test
def queue_counts_a_foreign_process_as_alive():
    q = _script("run_queue")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "running.pid").write_text("1")
        assert q.alive(d)
        real = q.os
        q.os = type("FakeOs", (), {"kill": staticmethod(lambda pid, sig: (_ for _ in ()).throw(PermissionError()))})
        try:
            (d / "running.pid").write_text("4242")
            assert q.alive(d)
        finally:
            q.os = real


@test
def queue_stops_after_two_quick_failures():
    import subprocess
    import time as clock
    q = _script("run_queue")
    q.git_commit = lambda allow_dirty=False: "test"
    q.command = lambda r, runs_dir, extra: [sys.executable, "-c", "raise SystemExit(3)"]
    q.time = type("FakeTime", (), {"sleep": staticmethod(lambda s: clock.sleep(0.05)), "time": staticmethod(clock.time)})
    argv = sys.argv
    with tempfile.TemporaryDirectory() as tmp:
        sys.argv = ["run_queue.py", "--workers", "1", "--runs_dir", f"{tmp}/runs", "--logs_dir", f"{tmp}/logs"]
        try:
            q.main()
            raise AssertionError("the queue exited with code 0")
        except SystemExit as e:
            assert e.code == 1, e.code
        finally:
            sys.argv = argv
        log = (Path(tmp) / "logs" / "queue.log").read_text()
    assert log.count(" start ") == 2 and log.count("FAILED (exit 3)") == 2, log
    assert "two runs in a row failed at once: no new runs start" in log and "queue end: 2 failed" in log


@test
def jpeg2000_settings_and_payload():
    from PIL import Image
    img = (torch.rand(32, 32, 3, generator=torch.Generator().manual_seed(1)) * 255).round().byte().numpy()
    seen = []
    save = Image.Image.save
    Image.Image.save = lambda self, fp, format=None, **kw: (seen.append(kw), save(self, fp, format, **kw))[1]
    try:
        data, sot = digital._encode(Image.fromarray(img), 12.0, 3)
    finally:
        Image.Image.save = save
    assert seen[0]["mct"] == 1 and seen[0]["irreversible"] is True and seen[0]["no_jp2"] is True
    cod = data.find(b"\xff\x52")
    assert data[cod + 8] == 1, "COD: multiple component transform off"
    assert data[cod + 13] == 0, "COD: wavelet is not the irreversible 9-7"
    assert data[cod + 9] == 2, "COD: decomposition levels"
    psot = int.from_bytes(data[sot + 6:sot + 10], "big")
    payload = data[sot + 14:-2]
    assert psot == len(data) - sot - 2 and len(payload) == len(data) - sot - digital.TILE_OVERHEAD == psot - 14
    assert data[sot + 12:sot + 14] == b"\xff\x93" and data[-2:] == b"\xff\xd9" and len(payload) > 0


def _traced_training(argv, n_images=64):
    """Run train.py on random images on the CPU. Returns the run folder and, per training batch,
    the true SNR and h given to the channel and the side information given to encode and decode."""
    train = _script("train")
    train.load_cifar10 = lambda root, train=True: torch.rand(n_images, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    train.MONITOR_IMAGES, train.device = 32, lambda: torch.device("cpu")
    batches = []

    class Traced(DeepJSCC):
        def forward(self, x, snr_db, side=None, h=None, power_tile=None, noise=None):
            if self.training:
                batches.append(dict(snr=snr_db.clone(), h=h))
            return super().forward(x, snr_db, side, h, power_tile, noise)

        def encode(self, x, side=None, power_tile=None):
            if self.training:
                batches[-1]["enc"] = side
            return super().encode(x, side, power_tile)

        def decode(self, y, side=None):
            if self.training:
                batches[-1]["dec"] = side
            return super().decode(y, side)

    train.DeepJSCC = Traced
    tmp = tempfile.mkdtemp()
    a = train.get_args(argv + ["--c", "8", "--seed", "0", "--out", tmp, "--allow_dirty"])
    train.main(argv + ["--c", "8", "--seed", "0", "--out", tmp, "--allow_dirty"])
    return Path(tmp) / a.name, batches


@test
def training_passes_the_right_side_information():
    one = ["--epochs", "1", "--lr_drop", "1"]
    for argv, check in (
            (["--channel", "awgn", "--kind", "fixed", "--snr", "7"], lambda b: b["enc"] is None and (b["snr"] == 7).all()),
            (["--channel", "awgn", "--kind", "blind"], lambda b: b["enc"] is None),
            (["--channel", "awgn", "--kind", "const"], lambda b: (b["enc"] == 10).all()),
            (["--channel", "awgn", "--kind", "adj"], lambda b: torch.equal(b["enc"], b["snr"])),
            (["--channel", "awgn", "--kind", "robust"], lambda b: (b["enc"] - b["snr"]).std() > 1.0),
            (["--channel", "rayleigh", "--kind", "adj"], lambda b: torch.equal(b["enc"], b["snr"])),
            (["--channel", "rayleigh", "--kind", "inst"],
             lambda b: torch.allclose(b["enc"], snrlib.inst_snr_db(b["snr"], b["h"]))),
    ):
        run, batches = _traced_training(argv + one)
        shutil.rmtree(run.parent)
        assert len(batches) == 1, argv
        b = batches[0]
        assert check(b) and b["enc"] is b["dec"], argv
        assert argv[3] == "fixed" or (b["snr"].min() >= 0 and b["snr"].max() <= 20 and b["snr"].std() > 3), argv
        assert (b["h"] is None) == (argv[1] == "awgn"), argv
        if b["h"] is not None:
            assert b["h"].shape == (64, 1, 2), b["h"].shape


@test
def rayleigh_fade_is_one_per_image():
    ch = Channel("rayleigh")
    h = ch.draw_h(16, "cpu")
    assert h.shape == (16, 1, 2)
    x = PowerNormalization()(torch.randn(16, 8, 4, 4)).flatten(1)
    y = ch(x, torch.full((16, 1), 10.0), h, noise=torch.zeros_like(x)).view(16, -1, 2)
    xc = torch.complex(*x.view(16, -1, 2).unbind(-1))
    gain = torch.complex(*y.unbind(-1)) / xc
    assert torch.allclose(gain, torch.complex(*h.view(16, 1, 2).unbind(-1)).expand_as(gain), atol=1e-4)
    assert gain.std(dim=1).abs().max() < 1e-4 and gain[:, 0].std().abs() > 0.1


@test
def learning_rate_clip_and_done_file():
    from jscc.common import file_sha
    clips, steps = [], []
    clip, step = torch.nn.utils.clip_grad_norm_, torch.optim.Adam.step

    def traced_clip(params, max_norm, *a, **kw):
        params = list(params)
        norm = clip(params, max_norm, *a, **kw)
        clips.append((max_norm, norm.item(), torch.cat([p.grad.flatten() for p in params]).norm().item()))
        return norm

    def traced_step(self, *a, **kw):
        steps.append(self.param_groups[0]["lr"])
        return step(self, *a, **kw)

    torch.nn.utils.clip_grad_norm_, torch.optim.Adam.step = traced_clip, traced_step
    try:
        run, _ = _traced_training(["--channel", "awgn", "--kind", "adj", "--epochs", "76"], n_images=4)
    finally:
        torch.nn.utils.clip_grad_norm_, torch.optim.Adam.step = clip, step
    import csv
    import json
    lrs = [float(r["lr"]) for r in csv.DictReader(open(run / "log.csv"))]
    assert lrs == [1e-3] * 74 + [1e-4] * 2 and steps == lrs, lrs
    assert all(m == 1.0 for m, _, _ in clips) and len(clips) == 76
    assert all(abs(after - min(before, 1.0)) < 1e-4 for _, before, after in clips), clips
    done = json.loads((run / "done.json").read_text())
    assert done["model_sha"] == file_sha(run / "model.pt") and done["epochs"] == 76
    assert not (run / "running.pid").exists()
    shutil.rmtree(run.parent)


@test
def gradient_clip_really_clips():
    """Targets far outside [0, 1] give a gradient norm far above 1.0; train.py must clip it to exactly 1.0."""
    import csv
    train = _script("train")
    train.load_cifar10 = lambda root, train=True: 50 * torch.rand(4, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    train.MONITOR_IMAGES, train.device = 4, lambda: torch.device("cpu")
    seen, clip = [], torch.nn.utils.clip_grad_norm_

    def traced_clip(params, max_norm, *a, **kw):
        params = list(params)
        before = torch.cat([p.grad.flatten() for p in params]).norm().item()
        norm = clip(params, max_norm, *a, **kw)
        seen.append((max_norm, before, norm.item(), torch.cat([p.grad.flatten() for p in params]).norm().item()))
        return norm

    torch.nn.utils.clip_grad_norm_ = traced_clip
    try:
        with tempfile.TemporaryDirectory() as tmp:
            train.main(["--channel", "awgn", "--c", "8", "--kind", "adj", "--seed", "0", "--epochs", "2", "--lr_drop",
                        "2", "--out", tmp, "--allow_dirty"])
            log = list(csv.DictReader(open(Path(tmp) / "awgn_c8_adj_s0" / "log.csv")))
    finally:
        torch.nn.utils.clip_grad_norm_ = clip
    assert len(seen) == 2 and all(m == 1.0 for m, _, _, _ in seen), seen
    for _, before, reported, after in seen:
        assert before > 2.0, f"no real clip: gradient norm {before} before the clip"
        close(reported, before, 1e-3 * before)
        close(after, 1.0, 1e-4)
    assert all(float(r["frac_clipped"]) == 1.0 and float(r["grad_norm_max"]) > 2.0 for r in log), log


@test
def submission_build_needs_final_results():
    """build_report.py on the main results stops before it writes anything unless check_results --final passes."""
    import contextlib
    import io
    br = _script("build_report")
    with tempfile.TemporaryDirectory() as tmp:
        ck = _checkout(Path(tmp) / "ck")
        (ck / "results").mkdir()
        (ck / "scripts").mkdir()
        shutil.copy(ROOT / "scripts" / "claims.py", ck / "scripts" / "claims.py")
        br.ROOT = ck
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            try:
                br.main([])
                code = 0
            except SystemExit as e:
                code = e.code
        text = log.getvalue()
        assert code == 1 and "not for submission: check_results --final fails" in text, text
        assert "== claims" not in text and not (ck / "report").exists() and not (ck / "build").exists()


@test
def final_build_checks_every_number_in_the_pdf():
    """A final build reads every number of its PDF text, fails on DRAFT and TODO,
    stops on an open TODO marker before it writes anything, and builds only report/report.tex."""
    import contextlib
    import io
    cn = _module("checks/check_numbers.py", "check_numbers")
    allow = ROOT / "checks" / "literal_allowlist.txt"
    with tempfile.TemporaryDirectory() as tmp:
        root = _number_root(Path(tmp) / "ck")
        _main_claims(root)
        aux = "\\newlabel{fig:a}{{3}{2}}\\bibcite{xu}{1}\\bibcite{yuan}{2}\n"
        bbl = "\\bibitem{xu} J. Xu, \\emph{Wireless}, vol. 32, pp. 2315--2328, 2022.\n"
        good = ("At an SNR of 10 dB, G is 1.07 dB [1], [2, Sec. 4.4]. Fig. 3 shows it, as in (1)\n"
                "Xu et al. (2022) trained for 1,280 epochs on CIFAR-10.\nx = y (1)\n2\nREFERENCES\n"
                "[1] J. Xu, Wireless, vol. 32, pp. 2315-2328, 2022.\n")
        assert cn.check_pdf_text(good, root, allow, aux, bbl) == [], cn.check_pdf_text(good, root, allow, aux, bbl)
        for bad, part in (("G is 1.37 dB.", "'1.37'"), ("adj saves 3 dB SNR.", "'3'"),
                          ("at an SNR of 3 dB lower", "'3'"), ("as in [17]", "'17'"), ("G > L at 9 of 11 SNRs", "'9'"),
                          ("a gain of 163,901 weights", "'163,901'"), ("trained in 2019", "'2019'"),
                          ("x = y (1) and 27", "'27'"), ("tick 26", "'26'")):
            fails = cn.check_pdf_text(bad, root, allow, aux, bbl)
            assert any(part in f for f in fails), (bad, fails)
        # an allowlist literal passes only inside its context phrase (the same phrase the source check reads), and
        # not right next to a comparison word; a number in a generated file still passes anywhere (open item)
        ctx_allow = Path(tmp) / "context_allowlist.txt"  # its own lines: the test does not depend on the report's list
        ctx_allow.write_text(
            "3 | \\(3\\) A sweep over the number of pilots | list label (3), a position in a list\n"
            "0 | \\[0,1\\], so it has n = 3HW values | n = 3HW and the pixel range\n"
            "10 | learning rate of 10-3, divided by 10 from epoch 75 | learning rate step in the PDF text\n")
        allow_all, allow = allow, ctx_allow
        for ok in ("Not found. (3) A sweep over the number of pilots with the exact distribution.",
                   "An image has H x W pixels in [0,1], so it has n = 3HW values.",
                   "Adam runs with a learning rate of 10-3, divided by 10 from epoch 75."):
            fails = cn.check_pdf_text(ok, root, allow, aux, bbl)
            assert fails == [], (ok, fails)
        for bad, part in (("A bare 3 elsewhere, though 3 is listed with a context.", "'3'"),
                          ("(3) A sweep over the number of pilots gain", "'3'"),
                          ("Divided by 10 from epoch 75 gain", "'75'"), ("the epoch 75 only", "'75'")):
            fails = cn.check_pdf_text(bad, root, allow, aux, bbl)
            assert any(part in f for f in fails), (bad, fails)
        allow = allow_all
        assert cn.check_pdf_text("tick 26", root, allow, aux, bbl, figure_texts=["PSNR (dB)\n26\n24"]) == []
        assert cn.check_pdf_text("REFERENCES\n[1] vol. 32, 2022.", root, allow, aux, bbl) == []
        assert cn.check_pdf_text("REFERENCES\n[1] pp. 15 002–15 017.", root, allow, aux,
                                 bbl + "pp. 15\\,002--15\\,017.\n") == []
        assert cn.check_pdf_text("vol. 32", root, allow, aux, bbl)  # a .bbl number only in the reference list
        # the build itself, with the gate and the source checks passed (they have their own tests)
        if not shutil.which("tectonic") or not shutil.which("swift"):
            print("SKIP tectonic or swift is not installed: the final build is not run")
            return
        br = _script("build_report")
        br.ROOT = root
        (root / "checks").mkdir(exist_ok=True)
        (root / "scripts").mkdir(exist_ok=True)
        shutil.copy(allow, root / "checks" / "literal_allowlist.txt")
        shutil.copy(ROOT / "scripts" / "claims.py", root / "scripts" / "claims.py")
        real = br.run
        br.run = lambda cmd, label: True if label != "tectonic" else real(cmd, label)

        def build(body, *argv):
            (root / "report" / "report.tex").write_text(
                "\\documentclass{article}\\pagestyle{empty}\\input{numbers}\\begin{document}" + body + "\n\\end{document}\n")
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                try:
                    br.main(list(argv))
                    code = 0
                except SystemExit as e:
                    code = e.code
            return code, log.getvalue()
        code, out = build("At an SNR of 10~dB, G is \\GainAdjConstAwgnCSixteenTen~dB.")
        assert code == 0 and "PASS" in out, out[-2000:]
        for body, part in (("G is 1\\relax.37~dB.", "'1.37' in the PDF text"), ("G is \\char49.39~dB.", "'1.39'"),
                           ("DRAFT", "the text holds DRAFT"),
                           ("\\newcommand{\\Z}{\\GainAdjConstAwgnCSixteenTen}\\Z{}1~dB", "'1.071'")):
            code, out = build(body)
            assert code == 1 and part in out, (body, out[-2000:])
        shutil.rmtree(root / "build")
        code, out = build("\\newcommand{\\ResultTODO}[1]{#1}\\ResultTODO{write G}")
        assert code == 1 and "report/report.tex:1: \\ResultTODO is open" in out and not (root / "build").exists(), out
        code, out = build("\\newcommand{\\ResultTODO}[1]{#1}\\ResultTODO{write G}", "--draft")
        assert code == 0, out[-2000:]
        try:
            br.main(["--tex", str(root / "report" / "other.tex")])
            raise AssertionError("--tex other.tex was accepted")
        except SystemExit as e:
            assert "build only report/report.tex" in str(e), e


@test
def smoke_dry_run_builds_a_test_document():
    """claims, numbers, one figure with its manifest and a one-page IEEEtran document, all in a test folder."""
    import subprocess
    if not shutil.which("tectonic"):
        print("SKIP tectonic is not installed: the build step of the dry run is not tested")
        return
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        res, out = tmp / "smoke" / "results", tmp / "smoke" / "dryrun"
        _fake_results(res)
        _fake_rayleigh(res)
        lit = tmp / "lit.tsv"
        lit.write_text("key\tclaim_id\tvalue\tunit\tlocation\tquote\tstatus\tchecked\n"
                       "polyanskiy2010channel\tFixture\t9.99\tdB\tFIXTURE\tnot a real number\tPLOT-READ\t2026-12-08\n")
        py = [sys.executable, "-B"]
        r = subprocess.run(py + [ROOT / "scripts" / "figures.py", "--results", res, "--out", out / "figures",
                                 "--only", "v1_rayleigh"], capture_output=True, text=True)
        assert r.returncode == 0 and (out / "figures" / "MANIFEST.tsv").exists(), r.stdout + r.stderr
        (out / "report").mkdir(parents=True)
        doc = out / "report" / "test.tex"
        body = ("\\documentclass[conference]{IEEEtran}\n\\usepackage{graphicx}\n\\input{numbers}\n\\input{litnumbers}\n"
                "\\begin{document}\n\\title{Dry run}\\maketitle\n"
                "At an SNR of 10~dB, G is \\GainAdjConstAwgnCSixteenTen~dB (seeds \\GainAdjConstAwgnCSixteenTenSeedZero, "
                "\\GainAdjConstAwgnCSixteenTenSeedOne{} and \\GainAdjConstAwgnCSixteenTenSeedTwo~dB). At an SNR of 11~dB, G is "
                "\\FailedClaim{GainAdjConstAwgnCSixteenEleven}~dB. A paper reports \\LitFixture~dB \\cite{polyanskiy2010channel}.\n"
                "\\begin{figure}[h]\\includegraphics[width=\\linewidth]{../figures/v1_rayleigh.pdf}\\end{figure}\n"
                "\\bibliographystyle{IEEEtran}\\bibliography{refs}\n\\end{document}\n")
        doc.write_text(body)
        build = py + [ROOT / "scripts" / "build_report.py", "--results", res, "--out", out, "--tex", doc, "--lit", lit]
        r = subprocess.run(build, capture_output=True, text=True)
        assert r.returncode == 0 and "PASS" in r.stdout, r.stdout[-3000:] + r.stderr[-2000:]
        text = (out / "build" / "test.txt").read_text() if (out / "build" / "test.txt").exists() else None
        if text is not None:
            for part in ("1.07SMOKE", "about 9.99", "(fails the claim rule)", "[1]"):
                assert part in text.replace("\n", " "), (part, text)
        assert "SMOKE" in (out / "report" / "numbers.tex").read_text()
        r = subprocess.run(build + ["--draft"], capture_output=True, text=True)  # a draft: every page marked
        assert r.returncode == 0 and "PASS" in r.stdout, r.stdout[-3000:] + r.stderr[-2000:]
        if (out / "build" / "test.txt").exists():
            assert "DRAFT: checks/check_results.py --final has not passed" in (out / "build" / "test.txt").read_text()
        for bad, part in (("\\ref{nolabel}", "undefined reference"), ("\\PsnrJpegCapacityCSixteenTen", "check_numbers failed"),
                          ("\\GainAdjConstAwgnCSixteenEleven", "check_numbers failed"), ("\\cite{nokey}", "check_citations failed")):
            doc.write_text(body.replace("\\end{document}", bad + "\n\\end{document}"))
            r = subprocess.run(build + ["--skip-pdf-text"], capture_output=True, text=True)
            assert r.returncode != 0 and part in r.stdout, (bad, r.stdout[-2000:])
        r = subprocess.run(py + [ROOT / "scripts" / "build_report.py", "--results", res], capture_output=True, text=True)
        assert r.returncode != 0 and "needs --out" in r.stdout + r.stderr


@test
def training_refuses_a_run_folder_in_use():
    train = _script("train")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "awgn_c8_adj_s0").mkdir()
        (Path(tmp) / "awgn_c8_adj_s0" / "running.pid").write_text("1")
        _refused(lambda: train.main(["--channel", "awgn", "--c", "8", "--kind", "adj", "--seed", "0", "--epochs", "1",
                                     "--out", tmp, "--allow_dirty"]), "is training this run already")


COMPARISON_ATTACKS = [  # (source line, a part of the expected failure): each line must fail on its own
    # M-A: a comparison word anywhere in the sentence of a number that an allowlist phrase or a grid point excuses
    ("At an SNR of 10~dB, the digital link is better than const.", "'10 dB'"),
    ("The gain is large, but only for the models trained at an SNR of 10~dB.", "'10 dB'"),
    ("Trained in 2~dB steps, adj is better.", "'2 dB'"),
    ("Pilots: N = 64 is 25\\,\\% of k, so the cost is lower.", "'25 %'"),
    ("With an offset of 2~dB the loss is the same, a gain nowhere.", "'2 dB'"),
    ("An SNR grid from 0 to 20~dB saves time.", "'0 dB'"),
    # more comparison words
    ("At an SNR of 10~dB, The loss decreases.", "'10 dB'"),
    ("At an SNR of 10~dB, The error increases.", "'10 dB'"),
    ("At an SNR of 10~dB, The PSNR drops.", "'10 dB'"),
    ("At an SNR of 10~dB, adj exceeds const.", "'10 dB'"),
    ("At an SNR of 10~dB, adj outperforms const.", "'10 dB'"),
    ("At an SNR of 10~dB, adj beats const.", "'10 dB'"),
    ("At an SNR of 10~dB, adj is ahead of const.", "'10 dB'"),
    ("At an SNR of 10~dB, adj is above const.", "'10 dB'"),
    ("At an SNR of 10~dB, adj is below const.", "'10 dB'"),
    ("At an SNR of 10~dB, The cost is paid.", "'10 dB'"),
    ("At an SNR of 10~dB, The curves cross.", "'10 dB'"),
    ("At an SNR of 10~dB, The link degrades.", "'10 dB'"),
    # M-B: a number glued to a letter or inside a subscript is a number
    (r"The gain is $G_{1.37}$\,dB.", "1.37"), (r"The gain is G1.37\,dB.", "1.37"), ("The top-9 models.", "'9'"),
    ("The models are 10 in all.", "'10'"), (r"$h_{0.5}$ is typed.", "0.5"), ("A G1.37.", "'1.37'"),
]
COMPARISON_GOOD = ("\\input{numbers}\\input{litnumbers}\n"
            "The gain is large. At an SNR of 10~dB the model is trained. Trained from 0 to 20~dB in 2~dB steps.\n\n"
            "The loss is small.\n\nPilots: N = 64 is 25\\,\\% of k.\n"
            "See Sec.~4.2 for the gain. The $V_7$ run, V7, D28 and G3 on CIFAR-10 use $\\log_2 M$ and $x_1$; "
            "the key xu2022wireless is a name, JPEG2000 too.\n")


@test
def number_check_guards_comparison_words_and_glued_numbers():
    """Source check: a comparison word in the sentence of an excused number fails, a number
    glued to a letter or in a subscript is checked, a trivial quote in the allowlist is refused."""
    cn = _module("checks/check_numbers.py", "check_numbers")
    allow = ROOT / "checks" / "literal_allowlist.txt"
    with tempfile.TemporaryDirectory() as tmp:
        root = _number_root(tmp)
        (root / "report" / "main.tex").write_text(COMPARISON_GOOD)
        _main_claims(root)
        assert cn.check(root, allow) == [], cn.check(root, allow)
        for i, (line, _) in enumerate(COMPARISON_ATTACKS):
            (root / "report" / f"comparison_{i:02d}.tex").write_text("\\input{numbers}\n" + line + "\n")
        fails = cn.check(root, allow)
        for i, (line, part) in enumerate(COMPARISON_ATTACKS):
            mine = [f for f in fails if f.startswith(f"report/comparison_{i:02d}.tex")]
            assert any(part in f for f in mine), (line, mine)
        assert not [f for f in fails if not f.startswith("report/comparison_")], fails
        # the quote check: fewer than three words, or no letters
        bad = Path(tmp) / "quotes.txt"
        bad.write_text('0 | 0 to 20, step 2 | grid, PLAN.md: "-"\n'
                       '1 | for 1, 4 and 16 pilots | pilots, DECISIONS.md: "awgn"\n'
                       '2 | in 2 dB steps | step, PLAN.md: "no fading"\n'
                       '3 | (3) A sweep over the number of pilots | list, PLAN.md: "1 2 3"\n'
                       '4 | (4) A second sweep | list, DECISIONS.md: "100 epochs, batch 64"\n')
        (root / "PLAN.md").write_text("A test plan: 100 epochs, batch 64.\n")  # a stand-in that holds the one real quote
        text = "\n".join(cn.check(root, bad))
        assert text.count("is trivial") == 4 and "'100 epochs, batch 64' is trivial" not in text, text
        assert "100 epochs, batch 64" not in text


@test
def final_pdf_text_guards_comparison_words_and_glued_numbers():
    """Catch-all of a final build: next to a comparison word only the value of a claim macro
    that the report uses prints (also a generated value or an allowlist literal), and a glued number is read."""
    cn = _module("checks/check_numbers.py", "check_numbers")
    allow = ROOT / "checks" / "literal_allowlist.txt"
    with tempfile.TemporaryDirectory() as tmp:
        root = _number_root(tmp)
        _main_claims(root)
        (root / "report" / "main.tex").write_text("\\input{numbers}\n\\GainAdjConstAwgnCSixteenTen~dB\n")
        (root / "report" / "design.tex").write_text("\\newcommand{\\DesignSymbolsCEight}{10}\n"
                                                    "\\newcommand{\\DesignWeights}{4}\n")  # generated values 10 and 4
        aux = "\\newlabel{fig:a}{{3}{2}}\\bibcite{xu}{1}\n"

        def run(text):
            return cn.check_pdf_text(text, root, allow, aux, "")
        for ok in ("At an SNR of 10 dB, G is 1.07 dB.", "The gain is 1.07 dB.", "The gain is large. adj uses 10 dB.",
                   "adj uses 10 dB at an SNR of 10 dB.", "The gain is shown in Fig. 3 and in [1].\n2",
                   "See Sec. 4.4 for the gain.", "CIFAR-10, V7, D28, G3, σ2/2 and log2 M and x1.",
                   "Deep Learning, University, Fall 2026\nThe gain is large.",
                   *(f"adj {w} const by 1.07 dB." for w in ("decreases", "increases", "drops", "exceeds", "outperforms",
                                                            "beats", "is ahead of", "is above", "is below", "costs",
                                                            "crosses", "degrades"))):
            assert run(ok) == [], (ok, run(ok))
        for bad, part in (("adj is always 10 dB better.", "'10'"), ("The gain is 1.07 dB, at an SNR of 10 dB.", "'10'"),
                          ("The gain is 1.07 dB and the gain is 1.07 dB.", "'1.07'"),
                          ("The gain is large, 1 dB at an SNR of 10 dB.", "'1'"),
                          ("A sweep: (3) The loss is lower, and 4 pilots help.", "'4'"),
                          ("A gain: the top 10 in all.", "'10'"),
                          ("G1.37 dB", "'1.37'"), ("top-9 models", "'9'"), ("a gain of 3 dB", "'3'"),
                          ("The gain is large.\n\nEnough. The G1.37 dB is shown.", "'1.37'"),
                          *((f"adj {w} const by 5 dB.", "'5'") for w in ("decreases", "increases", "drops", "exceeds",
                                                                      "outperforms", "beats", "is ahead of", "is above",
                                                                      "is below", "costs", "crosses", "degrades"))):
            assert any(part in f for f in run(bad)), (bad, run(bad))


@test
def final_pdf_text_counts_literature_macros_per_use():
    """M-A: a macro of litnumbers.tex that the report uses pays for its value next to a comparison word, once per
    use; the same value typed by hand does not pass, also when the literature macro is not used."""
    cn = _module("checks/check_numbers.py", "check_numbers")
    allow = ROOT / "checks" / "literal_allowlist.txt"
    with tempfile.TemporaryDirectory() as tmp:
        root = _number_root(tmp)
        _main_claims(root)
        (root / "report" / "litnumbers.tex").write_text(
            "\\newcommand{\\LitMissing}[1]{\\textbf{??}\\PackageWarning{litnumbers}{x #1}}\n"
            "\\newcommand{\\LitDropA}{0.29}   % src\n\\newcommand{\\LitDropB}{5.96}   % src\n")
        main = root / "report" / "main.tex"
        pdf = "At the smaller error variance, a PSNR decrease of up to 0.29 dB is a loss for DeepJSCC."
        main.write_text("\\input{numbers}\n\\LitDropA~dB\n")
        assert cn.claim_budget(root).get("0.29") == 1, cn.claim_budget(root)
        assert cn.check_pdf_text(pdf, root, allow) == [], cn.check_pdf_text(pdf, root, allow)
        # a typed copy is a second use: the budget is one
        assert any("'0.29'" in f and "claim or literature macro" in f
                   for f in cn.check_pdf_text(pdf + " " + pdf, root, allow)), cn.check_pdf_text(pdf + " " + pdf, root, allow)
        # the macro is not used: the typed value fails
        main.write_text("\\input{numbers}\n\\LitDropB~dB\n")
        assert cn.claim_budget(root).get("0.29") == 0
        assert any("'0.29'" in f for f in cn.check_pdf_text(pdf, root, allow)), cn.check_pdf_text(pdf, root, allow)


@test
def number_check_counts_marked_claims_and_breaks_at_headings():
    """\\FailedClaim{X} and \\DrawSensitiveClaim{X} are uses of X for the comparison-word
    budget; a heading or caption title ends a sentence in the source check and in the PDF check."""
    import json
    cn = _module("checks/check_numbers.py", "check_numbers")
    allow = ROOT / "checks" / "literal_allowlist.txt"
    with tempfile.TemporaryDirectory() as tmp:
        root = _number_root(tmp)
        _main_claims(root)
        main = root / "report" / "main.tex"
        # the value of a failed claim pays for itself, once per use
        main.write_text("\\input{numbers}\nThe gain is \\FailedClaim{GainAdjConstAwgnCSixteenEleven}, so no gain can "
                        "be claimed.\n")
        assert cn.check(root, allow) == [], cn.check(root, allow)
        assert cn.claim_budget(root).get("0.13") == 1
        pdf = "The gain is 0.13 (fails the claim rule), so no gain can be claimed."
        assert cn.check_pdf_text(pdf, root, allow) == [], cn.check_pdf_text(pdf, root, allow)
        assert any("'0.13'" in f for f in cn.check_pdf_text(pdf + " " + pdf, root, allow)), cn.check_pdf_text(pdf + " " + pdf, root, allow)
        # source: the heading title is its own sentence
        for good in ("\\subsection{Gain against loss}At an SNR of 10~dB, $G$ is \\GainAdjConstAwgnCSixteenTen~dB.",
                     "\\section*{The loss}At an SNR of 10~dB, $G$ is \\GainAdjConstAwgnCSixteenTen~dB.",
                     "\\subsection[Gain]{Gain against loss} At an SNR of 10~dB the model is trained."):
            main.write_text("\\input{numbers}\n" + good + "\n")
            assert cn.check(root, allow) == [], (good, cn.check(root, allow))
        for bad in ("\\subsection{Results}At an SNR of 10~dB the gain is larger.",
                    "\\subsection{Gain against loss At an SNR of 10~dB}"):
            main.write_text("\\input{numbers}\n" + bad + "\n")
            assert any("'10 dB'" in f for f in cn.check(root, allow)), bad
        # PDF: an IEEEtran heading line ends the sentence before and after it
        main.write_text("\\input{numbers}\n\\GainAdjConstAwgnCSixteenTen~dB\n")
        for good in ("C. Gain against loss\nAt an SNR of 10 dB the model is trained.",
                     "IV. RESULTS AND LOSSES\nAt an SNR of 10 dB the model is trained.",
                     "The gain is 1.07 dB.\nb) Losses\nTrained at an SNR of 10 dB."):
            assert cn.check_pdf_text(good, root, allow) == [], (good, cn.check_pdf_text(good, root, allow))
        for bad in ("Gain against loss\nAt an SNR of 10 dB the model is trained.",
                    "C. Gain against loss\nAt an SNR of 10 dB the loss is lower."):
            assert any("'10'" in f for f in cn.check_pdf_text(bad, root, allow)), bad
        # the same for a claim that changes with the fading draws
        shutil.rmtree(root / "results")
        moved = [[30.4, 30.4, 29.6, 29.6, 30.0], [30.5, 30.5, 29.7, 29.7, 30.1], [30.45, 30.45, 29.65, 29.65, 30.05]]
        _fake_rayleigh_draws(root / "results", moved)
        _main_claims(root)
        cid = "GainMinusLossOffsetBothRayCSixteenEpsPlusOneTen"
        tex = next(c for c in json.loads((root / "results" / "claims.json").read_text())["claims"] if c["id"] == cid)["tex"]
        main.write_text(f"\\input{{numbers}}\nThe gain is \\DrawSensitiveClaim{{{cid}}}~dB.\n")
        assert cn.check(root, allow) == [], cn.check(root, allow)
        pdf = f"The gain is {tex} (changes with the fading draws, D41) dB."
        assert cn.check_pdf_text(pdf, root, allow) == [], cn.check_pdf_text(pdf, root, allow)


@test
def draft_figure_cannot_become_final_by_editing_the_manifest():
    """A draft figure file carries the marker, a final row for such a file fails, also for a PNG."""
    cf = _module("checks/check_figures.py", "check_figures")
    with tempfile.TemporaryDirectory() as tmp:
        root = _number_root(tmp)
        png = b"\x89PNG\r\n a draft figure " + cf.DRAFT_MARKER + b" tEXt"
        _fake_figure(root, "d.png", png, check="final")
        fails = cf.check(root)
        assert any("d.png" in f and "drawn as a draft" in f for f in fails), fails
        assert any("drawn as a draft" in f for f in cf.check(root, True))
        _fake_figure(root, "d.png", png, check="draft")
        assert not any("drawn as a draft" in f for f in cf.check(root)), cf.check(root)
        assert any("a draft figure" in f or "drawn as a draft" in f for f in cf.check(root, True))
        (root / "figures" / "d.png").unlink()
        (root / "figures" / "MANIFEST.tsv").write_text("\t".join(cf.COLUMNS) + "\n")
        _fake_figure(root, "a.pdf")  # a figure without the marker is untouched
        assert not any("drawn as a draft" in f for f in cf.check(root, True))


@test
def submission_build_refuses_skip_pdf_text():
    """--skip-pdf-text turns off the final checks of the PDF text, so a build for submission does not accept it."""
    import contextlib
    import io
    br = _script("build_report")
    with tempfile.TemporaryDirectory() as tmp:
        ck = _checkout(Path(tmp) / "ck")
        (ck / "results").mkdir()
        (ck / "scripts").mkdir()
        shutil.copy(ROOT / "scripts" / "claims.py", ck / "scripts" / "claims.py")
        br.ROOT = ck
        _refused(lambda: br.main(["--skip-pdf-text"]), "--skip-pdf-text is not allowed in a build for submission")
        assert not (ck / "build").exists() and not (ck / "report").exists()
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            try:
                br.main(["--draft", "--skip-pdf-text"])
            except SystemExit as e:
                assert "not allowed" not in str(e.code), e.code
        assert "not allowed" not in log.getvalue()


ASSERT_TEX = r"""\begin{abstract}
At $k/n = 1/12$, $G$ minus $L$ is positive with at least eight pilots at SNRs of 10 to 20\,dB. With up to four pilots, it is negative at low SNR.
\end{abstract}
\section{Results}
\paragraph{The gain}
At $k/n = 1/12$ and an SNR of 10\,dB it is \GainAdjConstAwgnCEightTen\,dB, with seeds at one value.
\paragraph{$G - L$}
At $k/n = 1/12$, $G - L$ is negative with one pilot at SNRs of 0 to 10\,dB. It is positive for $N = 8$ and $N = 16$ at SNRs of 10 to 20\,dB, and at an SNR of 0\,dB as an isolated pass. For $N = 32$ it is positive at SNRs of 0, 2 and 8 to 20\,dB.
\bibliographystyle{IEEEtran}
"""
E8 = "GainMinusLossCEightN"
ASSERT_ROWS = [  # id, substring, family, expected: the sentences of ASSERT_TEX that the mutations below change
    ("a-eight", "At $k/n = 1/12$, $G$ minus $L$ is positive with at least eight pilots at SNRs of 10 to 20\\,dB.", E8 + "(Eight|Sixteen|ThirtyTwo|SixtyFour)",
     "pass+ at SNR {10..20} subset ok (at least eight pilots: N = 32 and 64 also pass lower, N = 8 and 16 at 0 dB)"),
    ("a-four", "With up to four pilots, it is negative at low SNR.", E8 + "(One|Two|Four)",
     "pass- at SNR {2..4} subset ok (low SNR: N = 1 and 2 are also negative up to 10 and 8 dB)"),
    ("r-ten", "At $k/n = 1/12$ and an SNR of 10\\,dB it is \\GainAdjConstAwgnCEightTen\\,dB, with seeds at one value.", "GainAdjConstAwgnCEight", "snr of GainAdjConstAwgnCEightTen = 10"),
    ("r-n1", "At $k/n = 1/12$, $G - L$ is negative with one pilot at SNRs of 0 to 10\\,dB.", E8 + "One", "pass- at SNR {0..10}"),
    ("r-n8", "It is positive for $N = 8$ and $N = 16$ at SNRs of 10 to 20\\,dB, and at an SNR of 0\\,dB as an isolated pass.",
     E8 + "(Eight|Sixteen)", "pass+ at SNR {0, 10..20}; isolated pass+ at SNR {0}"),
    ("r-n32", "For $N = 32$ it is positive at SNRs of 0, 2 and 8 to 20\\,dB.", E8 + "ThirtyTwo", "pass+ at SNR {0, 2, 8..20}"),
]


def _assert_run(tmp, tex=ASSERT_TEX, rows=ASSERT_ROWS):
    ca = _module("checks/check_assertions.py", "check_assertions")
    (Path(tmp) / "r.tex").write_text(tex)
    (Path(tmp) / "t.tsv").write_text("\n".join(["\t".join(ca.HEADER)] + ["\t".join(r) for r in rows]) + "\n")
    return "\n".join(ca.check(ROOT, Path(tmp) / "t.tsv", Path(tmp) / "r.tex"))


@test
def text_assertions_pass_a_correct_row_and_catch_mutations():
    """A changed number word, a wrong claim macro, a flipped sign and a widened SNR range
    each fail the text check; the unchanged sentences pass; a changed sentence that no row covers fails."""
    with tempfile.TemporaryDirectory() as tmp:
        assert _assert_run(tmp) == "", _assert_run(tmp)
        mutations = {
            "number word": ("at least eight pilots", "at least two pilots"),
            "wrong macro": ("it is \\GainAdjConstAwgnCEightTen", "it is \\GainAdjConstAwgnCEightZero"),
            "sign flip": ("is negative with one pilot", "is positive with one pilot"),
            "range": ("positive for $N = 8$ and $N = 16$ at SNRs of 10 to 20", "positive for $N = 8$ and $N = 16$ at SNRs of 4 to 20"),
        }
        for name, (old, new) in mutations.items():
            assert old in ASSERT_TEX, name
            out = _assert_run(tmp, ASSERT_TEX.replace(old, new))
            assert "is not in r.tex" in out and "covers this sentence" in out, (name, out)


@test
def text_assertions_compare_with_claims_json():
    """A row that disagrees with claims.json fails (wrong sign, wrong set, wrong extreme, wrong count), a set
    that leaves out true passes is INCOMPLETE unless the row says 'subset ok (reason)', and a set with a point
    that does not pass fails."""
    with tempfile.TemporaryDirectory() as tmp:
        sentence = "At $k/n = 1/12$, $G - L$ is negative with one pilot at SNRs of 0 to 10\\,dB."
        tex = "\\section{Results}\n" + sentence + "\n\\bibliographystyle{x}\n"

        def one(expected, family="GainMinusLossCEightNOne", needle=sentence):
            return _assert_run(tmp, tex, [("x", needle, family, expected)])
        assert one("pass- at SNR {0..10}") == "", one("pass- at SNR {0..10}")
        assert "claimed at" in one("pass+ at SNR {0..10}"), one("pass+ at SNR {0..10}")
        assert "INCOMPLETE" in one("pass- at SNR {0..8}"), one("pass- at SNR {0..8}")
        assert one("pass- at SNR {0..8} subset ok (a test of the escape)") == ""
        assert "claimed at" in one("pass- at SNR {0..12} subset ok (a test of the escape)")
        assert "count pass- is 6" in one("count pass- = 5"), one("count pass- = 5")
        assert "not a grid point" in one("pass- at SNR {3}"), one("pass- at SNR {3}")
        assert "matches no claim" in one("pass- at SNR {0..10}", family="NoSuchFamily")
        assert "not written in the sentence" in one("min = GainMinusLossCEightNOneZero")
        macro = "\\GainAdjConstAwgnCEightFive{} and \\GainAdjConstAwgnCEightZero"
        small = "At $k/n = 1/12$ it is small: it lies between " + macro + "\\,dB."
        tex2 = "\\section{Results}\n" + small + "\n\\bibliographystyle{x}\n"
        row = lambda e: _assert_run(tmp, tex2, [("m", small, "GainAdjConstAwgnCEight", e)])
        good = "min = GainAdjConstAwgnCEightFive over SNR {0..20}; max = GainAdjConstAwgnCEightZero over SNR {0..20}"
        assert row(good) == "", row(good)
        assert "not GainAdjConstAwgnCEightFive" in row("max = GainAdjConstAwgnCEightFive over SNR {0..20}")
        # claims.json changed after the text was written: the same row now fails
        assert row(good) == ""
        import json
        doc = json.loads((ROOT / "results" / "claims.json").read_text())
        for c in doc["claims"]:
            if c["id"] == "GainAdjConstAwgnCEightZero":
                c["per_seed"] = {"0": 0.01, "1": 0.011, "2": 0.012}
                c["value"] = 0.011
        (Path(tmp) / "claims.json").write_text(json.dumps(doc))
        ca = _module("checks/check_assertions.py", "check_assertions")
        out = "\n".join(ca.check(ROOT, Path(tmp) / "t.tsv", Path(tmp) / "r.tex", Path(tmp) / "claims.json"))
        assert "not GainAdjConstAwgnCEightZero" in out, out


GUARD_MUTATIONS = {  # six false sentences that an earlier version of the check let pass
    "m1 k/n of the Rayleigh sentence": ("$-2$\\,dB at $k/n = 1/12$, an isolated", "$-2$\\,dB at $k/n = 1/6$, an isolated"),
    "m2 decoder to encoder": ("at most of these $L_{\\mathrm{dec}}$ is larger", "at most of these $L_{\\mathrm{enc}}$ is larger"),
    "m3 abstract k/n": ("ratio $k$/$n$~=~1/12, $G$", "ratio $k$/$n$~=~1/6, $G$"),
    "m4 outside to inside": ("$k/n = 1/12$, outside it.", "$k/n = 1/12$, inside it."),
    "m5 fading to AWGN": ("\\kind{inst}, which gets", "On AWGN, \\kind{inst}, which gets"),
    "m6 conclusion k/n": ("At $k/n = 1/12$, the input pays off", "At $k/n = 1/6$, the input pays off"),
}
GUARD_UNCOVERED = {  # two false sentences with data words that an earlier trigger list did not see
    "u1 never": "At $k/n = 1/12$, $G$ is never clear on AWGN.",
    "u2 beats": "With the true SNR, \\kind{adj} beats the digital baselines at $k/n = 1/6$ and high SNR.",
}


@test
def text_assertions_catch_the_guard_mutations():
    """The six mutations that wrongly passed now fail on a copy of report.tex (a row is
    one whole sentence), the two uncovered false sentences need a row, a row of the wrong k/n, channel or model fails,
    a part of a sentence fails, isolated looks at neighbours of either sign, and the real files pass."""
    ca = _module("checks/check_assertions.py", "check_assertions")
    real = (ROOT / "report" / "report.tex").read_text()
    tsv = ROOT / "checks" / "text_assertions.tsv"
    assert ca.check(ROOT, tsv, ROOT / "report" / "report.tex") == []
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "report.tex"
        for name, (old, new) in GUARD_MUTATIONS.items():
            assert real.count(old) == 1, name
            copy.write_text(real.replace(old, new))
            out = "\n".join(ca.check(ROOT, tsv, copy))
            assert "is not in report.tex as a whole sentence" in out, (name, out)
        for name, sentence in GUARD_UNCOVERED.items():
            anchor = "Estimating the fade $h$ was not tested."
            assert real.count(anchor) == 1
            copy.write_text(real.replace(anchor, anchor + " " + sentence))
            out = "\n".join(ca.check(ROOT, tsv, copy))
            assert "covers this sentence" in out and sentence[:15] in out, (name, out)
        # a row that holds only a part of a sentence fails, with its scope words outside
        part = "is clear at a minority of points on AWGN."
        row = ("p", part, "LossEncMinusDecAdjAwgnC.*", "minority pass")
        assert "only part of a sentence" in _assert_run(tmp, "\\section{Results}\nIt " + part + "\n\\bibliographystyle{x}\n", [row])

        def one(sentence, family, expected="all pass+"):
            tex = "\\section{Results}\n" + sentence + "\n\\bibliographystyle{x}\n"
            return _assert_run(tmp, tex, [("s", sentence, family, expected)])
        good = "At $k/n = 1/12$ with AWGN, \\kind{adj} minus \\kind{robust} is clearly positive."
        assert one(good, "LossCutRobustCEightN.*") == "", one(good, "LossCutRobustCEightN.*")
        assert "other k/n" in one(good.replace("1/12", "1/6"), "LossCutRobustCEightN.*")
        assert "names no k/n" in one("\\kind{adj} minus \\kind{robust} is clearly positive.", "LossCutRobustCEightN.*")
        assert "is about fading" in one("On fading, \\kind{adj} minus \\kind{robust} is clearly positive at $k/n = 1/12$.",
                                        "LossCutRobustCEightN.*".replace("C", "Awgn" "C", 1))
        assert "says AWGN" in one("On AWGN, \\kind{inst} minus \\kind{adj} is clearly positive at $k/n = 1/12$.", "GainInstAdjCEight")
        assert "says fading" in one("\\kind{adj} is clearly positive at $k/n = 1/12$.", "GainAdjConstRayCEight", "count pass+ = 1")
        assert "\\kind{robust} is not in this sentence" in one("\\kind{adj} minus \\kind{inst} is clearly positive at $k/n = 1/12$.",
                                                          "LossCutRobustCEightN.*")
        assert "does not" in one("\\kind{robust} is clearly positive at $k/n = 1/12$.", "GainInstAdjCEight")
        # isolated: no clear neighbour of either sign
        iso = "At $k/n = 1/12$ with AWGN, its clear value at an SNR of 0\\,dB is isolated."
        assert one(iso, "GainMinusLossCEightN(Eight|Sixteen)", "isolated pass+ at SNR {0}") == ""
        out = one(iso, "GainMinusLossOffsetDecAwgnCEightEpsMinusThree", "isolated pass+ at SNR {0}")
        assert "not isolated" in out and "either sign" in out, out


@test
def text_assertions_are_wired_and_the_real_rows_hold():
    """The builds run the check; the rows of checks/text_assertions.tsv hold for the report of this checkout."""
    ca = _module("checks/check_assertions.py", "check_assertions")
    assert ca.check(ROOT) == [], ca.check(ROOT)
    assert "check_assertions.py" in (ROOT / "scripts" / "build_report.py").read_text()
    assert '"check_assertions.py"' in (ROOT / "scripts" / "build_release.py").read_text()


@test
def allowlist_line_without_a_source_fails():
    """Every allowlist line needs a source, a file:line that exists (or a quote of design notes, which this
    repository does not ship); a line whose context matches nothing in the sources is reported STALE (a warning)."""
    cn = _module("checks/check_numbers.py", "check_numbers")
    with tempfile.TemporaryDirectory() as tmp:
        root = _number_root(tmp)
        (root / "report" / "main.tex").write_text(COMPARISON_GOOD)
        _main_claims(root)
        for name in ("PLAN.md", "DECISIONS.md"):  # short stand-ins, so that a file:line can exist or be past the end
            (root / name).write_text("line 1\nline 2\nline 3\n")
        allow = Path(tmp) / "a.txt"
        cases = {
            "0.50 | the level of adj is 0\\.50 dB | design note: nothing to look up": "no source",
            "0.50 | the level of adj is 0\\.50 dB | model line jscc/nothere.py line 3": "does not exist",
            "0.50 | the level of adj is 0\\.50 dB | PLAN.md line 99999": "past the end",
        }
        for line, part in cases.items():
            allow.write_text(line + "\n")
            fails = cn.read_allowlist(allow, root, got := [])
            assert any(part in f for f in got), (line, got)
        allow.write_text("0.50 | the level of adj is 0\\.50 dB | model line PLAN.md line 2\n"
                         "0.25 | the level of the rest is 0\\.25 dB | DECISIONS.md:3\n")
        info = []
        cn.read_allowlist(allow, root, got := [], info)
        assert not got and len(info) == 2, (got, info)
        warn = []
        cn.check(root, allow, warn=warn)
        assert len(warn) == 2 and all("STALE" in w for w in warn), warn
        (root / "report" / "extra.tex").write_text("\\input{numbers}\nThe level of the rest is 0.25~dB here.\n")
        warn = []
        cn.check(root, allow, warn=warn)
        assert len(warn) == 1 and "0.50" in warn[0], warn


@test
def release_build_fails_a_check_that_crashes():
    """scripts/build_release.py ignores only the history failures of a check that finished. A check that raises, ends
    with no output, or prints a history failure and then crashes fails the build; a finished check does not."""
    import contextlib
    import io
    br = _module("scripts/build_release.py", "build_release")
    py = sys.executable

    def run(code):
        with contextlib.redirect_stdout(io.StringIO()):
            return br.history_free([py, "-c", code], "test")
    crash = run("raise RuntimeError('x')")
    assert crash and "crashed or did not finish" in crash[-1], crash
    assert run("import sys; sys.exit(0)"), "a check with no output passed"
    history = "print('FAIL commit 1234 is not an ancestor of HEAD')"
    assert run(history + "; raise RuntimeError('x')"), "a check that crashed after a history failure passed"
    assert run(history + "; print('1 failures'); import sys; sys.exit(1)") == []
    assert run("print('PASS')") == []
    assert run("print('FAIL a real failure'); print('1 failures'); import sys; sys.exit(1)") == ["test: FAIL a real failure"]


from tests import test_style  # noqa: E402  (style check: tests/test_style.py)
TESTS.extend(test_style.TESTS)


if __name__ == "__main__":
    # python tests/run_tests.py [NAME ...]: only the tests whose name is NAME (or has NAME in it); none: every test
    chosen = [t for t in TESTS if not sys.argv[1:] or any(n in t.__name__ for n in sys.argv[1:])]
    if sys.argv[1:] and not chosen:
        sys.exit(f"no test has {sys.argv[1:]} in its name")
    failed = 0
    for t in chosen:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(chosen) - failed}/{len(chosen)} passed")
    sys.exit(1 if failed else 0)
