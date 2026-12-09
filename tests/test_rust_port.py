"""The Rust port (``rust/``) against this package.

Build the library first: ``cargo build --release -p nullyn-ffi`` in ``rust/``
(or point ``NULLYN_RS_LIB`` at it). Without it these tests skip, except the
check that the Rust copy of the model weights is up to date.

The notch layer agrees with Python to the last bit on the machines tested;
the closed-loop canceller agrees to ~1e-13 relative (FFT library and SIMD
summation order differ), even after many seconds of closed-loop feedback with
path changes. Tolerances below leave three or more orders of magnitude of
margin; every comparison also checks the discrete outcomes (notches placed,
path changes, fast-filter blocks) exactly.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

import _nullyn_rs as R
from nullyn import NullynEngine
from nullyn.demo import _howl_report, _impulse_response, _msg0_db, _path_filter, _pink, run_loop
from nullyn.engine import fifo_delay_samples
from nullyn.features import SideChain
from nullyn.filters import peaking_eq

ROOT = Path(__file__).resolve().parents[1]

needs_lib = pytest.mark.skipif(
    R.load() is None,
    reason="Rust library not built (cd rust && cargo build --release -p nullyn-ffi)",
)

# Output tolerance relative to the largest output sample.
NOTCH_RTOL = 1e-12
AFC_RTOL = 1e-9


def test_rust_weights_are_up_to_date():
    """rust/nullyn-dsp/src/weights.rs matches the shipped models (no build needed)."""
    r = subprocess.run([sys.executable, str(ROOT / "rust" / "tools" / "export_weights.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def _close(got, want, rtol):
    scale = float(np.max(np.abs(want))) or 1.0
    err = float(np.max(np.abs(got - want)))
    assert err <= rtol * scale, f"max |rust - python| = {err:.3g} ({err / scale:.3g} relative)"


def _same_stats(rs, py):
    assert set(rs) == set(py), set(rs) ^ set(py)
    for k, v in py.items():
        if isinstance(v, float):
            assert rs[k] == pytest.approx(v, rel=1e-9, abs=1e-12), k
        else:
            assert rs[k] == v, k


def _pitched(n, fs, seed=7):
    """Voiced-like pulse train (f0 80-160 Hz) with pauses, plus a little noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    f0 = 80 + 40 * (1 + np.sin(2 * np.pi * 0.3 * t))
    ph = np.cumsum(f0 / fs)
    x = signal.lfilter([1], [1, -0.95], (np.diff(np.floor(ph), prepend=0) > 0).astype(float))
    env = (np.sin(2 * np.pi * 0.5 * t) > -0.3).astype(float)
    return 0.05 * x * env + 0.002 * rng.standard_normal(n)


def _loop(proc, fs, src, *, chunk=None, change_at=None, ref_from=0.0, gain_db=4.0, delay_ms=12.0):
    """Closed acoustic loop; the feedback path changes at ``change_at`` seconds.

    The reference (speaker feed) is passed from ``ref_from`` seconds on.
    """
    delay = int(round(delay_ms * 1e-3 * fs))
    paths = [_path_filter(1250.0, fs), _path_filter(2200.0, fs)]
    b, a, sos = paths[0]
    h = _impulse_response(b, a, sos, delay, int(0.25 * fs), fs)
    K = 10 ** ((_msg0_db(h, fs) + gain_db) / 20)
    B = chunk or proc.block
    n = len(src) - len(src) % B
    zi_ba = np.zeros(max(len(a), len(b)) - 1)
    zi_sos = np.zeros((sos.shape[0], 2))
    spk = np.zeros(n + delay + B)
    out = np.zeros(n)
    changed = False
    proc.reset()
    for i in range(0, n, B):
        if change_at is not None and not changed and i >= change_at * fs:
            b, a, sos = paths[1]
            zi_sos = np.zeros((sos.shape[0], 2))
            changed = True
        f, zi_ba = signal.lfilter(b, a, spk[i:i + B], zi=zi_ba)
        fb, zi_sos = signal.sosfilt(sos, f, zi=zi_sos)
        mic = src[i:i + B] + fb
        ref = spk[delay + i - B:delay + i] if i >= B else np.zeros(B)
        y = proc.process(mic, ref if i >= ref_from * fs else None)
        spk[delay + i:delay + i + B] = np.clip(K * y, -4.0, 4.0)
        out[i:i + B] = spk[delay + i:delay + i + B]
    return out


@needs_lib
def test_peaking_eq_matches():
    for fs in (16000, 44100, 48000):
        for f0 in (80.0, 1250.0, 7000.0):
            for g in (-30.0, -6.0, 0.0, 3.0):
                bp, ap = peaking_eq(f0, g, 20.0, fs)
                br, ar = R.peaking_eq(f0, g, 20.0, fs)
                np.testing.assert_allclose(br, bp, rtol=1e-15, atol=1e-15)
                np.testing.assert_allclose(ar, ap, rtol=1e-15, atol=1e-15)


@needs_lib
@pytest.mark.parametrize("fs", [16000, 44100, 48000])
def test_side_chain_features_match(fs):
    rng = np.random.default_rng(1)
    t = np.arange(int(2 * fs)) / fs
    x = (0.05 * rng.standard_normal(t.size)
         + 0.3 * np.sin(2 * np.pi * 1250 * t) * np.minimum(1, t)
         + 0.1 * np.sin(2 * np.pi * 3100 * t))
    py = SideChain(fs).push(x)
    rs = R.RustSideChain(fs).push(x)
    assert len(rs) == len(py) > 100
    for fp, fr in zip(py, rs, strict=True):
        assert [c["k"] for c in fp] == [c[0] for c in fr]
        for cp, cr in zip(fp, fr, strict=True):
            assert cr[1] == pytest.approx(cp["f"], rel=1e-12)
            np.testing.assert_allclose(cr[2], cp["x"], rtol=1e-9, atol=1e-9)


@needs_lib
@pytest.mark.parametrize("fs", [16000, 48000])
@pytest.mark.parametrize("detector", ["nullyn_v0", "nullyn_v0.1", "classic"])
def test_notch_engine_matches(fs, detector):
    """The notch layer in the demo's howling loop."""
    n = int(4.0 * fs)
    delay = int(round(12e-3 * fs))
    b, a, sos = _path_filter(1250.0, fs)
    K = 10 ** ((_msg0_db(_impulse_response(b, a, sos, delay, int(0.25 * fs), fs), fs) + 6.0) / 20)
    src = 0.02 * _pink(n, np.random.default_rng(0))
    pe = NullynEngine(fs=fs, mode="notch", detector=detector)
    re = R.RustEngine(fs=fs, mode="notch", detector=detector)
    yp, _ = run_loop(src, fs, delay, b, a, sos, K, processor=pe)
    yr, _ = run_loop(src, fs, delay, b, a, sos, K, processor=re)
    _close(yr, yp, NOTCH_RTOL)
    assert pe.stats()["notches_created"] >= 1
    _same_stats(re.stats(), pe.stats())


@needs_lib
@pytest.mark.parametrize("fs,secs", [(16000, 8.0), (48000, 6.0)])
@pytest.mark.parametrize("tracking", [True, False])
def test_closed_loop_matches(fs, secs, tracking):
    """Voiced source, feedback path change half-way."""
    src = _pitched(int(secs * fs), fs)
    pe = NullynEngine(fs=fs, mode="closedloop", tracking=tracking)
    re = R.RustEngine(fs=fs, mode="closedloop", tracking=tracking)
    yp = _loop(pe, fs, src, change_at=secs / 2)
    yr = _loop(re, fs, src, change_at=secs / 2)
    _close(yr, yp, AFC_RTOL)
    _same_stats(re.stats(), pe.stats())


@needs_lib
def test_path_change_detection_matches():
    """A low-pitched source that trips the path-change detector many times."""
    fs = 16000
    n = int(8 * fs)
    rng = np.random.default_rng(7)
    ph = np.cumsum(np.full(n, 70.0) / fs)
    src = 0.05 * signal.lfilter([1], [1, -0.9], (np.diff(np.floor(ph), prepend=0) > 0).astype(float))
    src += 0.002 * rng.standard_normal(n)
    pe = NullynEngine(fs=fs, mode="closedloop")
    re = R.RustEngine(fs=fs, mode="closedloop")
    yp = _loop(pe, fs, src, change_at=4.0)
    yr = _loop(re, fs, src, change_at=4.0)
    _close(yr, yp, AFC_RTOL)
    assert pe.stats()["n_path_changes"] > 10
    _same_stats(re.stats(), pe.stats())


@needs_lib
@pytest.mark.parametrize("chunk", [128, 480, 1000])
def test_fifo_callback_sizes_match(chunk):
    """Callbacks that are not a multiple of the 192-sample block go through the FIFO."""
    fs = 48000
    src = _pitched(int(4 * fs), fs)
    pe = NullynEngine(fs=fs, mode="closedloop")
    re = R.RustEngine(fs=fs, mode="closedloop")
    yp = _loop(pe, fs, src, chunk=chunk, change_at=2.0)
    yr = _loop(re, fs, src, chunk=chunk, change_at=2.0)
    _close(yr, yp, AFC_RTOL)
    _same_stats(re.stats(), pe.stats())


@needs_lib
def test_auto_mode_switches_to_closed_loop_like_python():
    """Auto mode: notch only until the first reference, then the canceller for good."""
    fs = 16000
    src = _pitched(int(5 * fs), fs)
    pe = NullynEngine(fs=fs, mode="auto")
    re = R.RustEngine(fs=fs, mode="auto")
    yp = _loop(pe, fs, src, ref_from=1.5)
    yr = _loop(re, fs, src, ref_from=1.5)
    _close(yr, yp, AFC_RTOL)
    assert pe.stats()["mode"] == "closedloop"
    _same_stats(re.stats(), pe.stats())


@needs_lib
@pytest.mark.parametrize("mode", ["auto", "notch"])
def test_demo_howl_is_suppressed(mode):
    """The ``nullyn demo`` loop with the Rust engine: the howl is gone."""
    fs = 16000
    n = 4 * fs
    delay = int(round(12e-3 * fs))
    b, a, sos = _path_filter(1250.0, fs)
    K = 10 ** ((_msg0_db(_impulse_response(b, a, sos, delay, int(0.25 * fs), fs), fs) + 6.0) / 20)
    src = 0.02 * _pink(n, np.random.default_rng(0))
    none, dry = run_loop(src, fs, delay, b, a, sos, K)
    assert _howl_report(none, dry, fs)["howl"]
    eng = R.RustEngine(fs=fs, mode=mode)
    y, dry = run_loop(src, fs, delay, b, a, sos, K, processor=eng, use_ref=(mode == "auto"))
    assert not _howl_report(y, dry, fs)["howl"]


@needs_lib
@pytest.mark.parametrize("mode", ["notch", "closedloop"])
def test_nonfinite_input_matches(mode):
    fs = 16000
    rng = np.random.default_rng(3)
    pe = NullynEngine(fs=fs, mode=mode)
    re = R.RustEngine(fs=fs, mode=mode)
    outs_p, outs_r = [], []
    for k in range(200):
        mic = 0.1 * rng.standard_normal(100)
        ref = 0.1 * rng.standard_normal(100)
        if k % 9 == 2:
            mic[k % 100] = np.nan
        if k % 13 == 5:
            ref[(3 * k) % 100] = -np.inf
            mic[0] = np.inf
        outs_p.append(pe.process(mic, ref))
        outs_r.append(re.process(mic, ref))
    yp, yr = np.concatenate(outs_p), np.concatenate(outs_r)
    assert np.all(np.isfinite(yr))
    _close(yr, yp, AFC_RTOL)
    assert re.stats()["nonfinite_samples"] == pe.stats()["nonfinite_samples"] > 0


@needs_lib
def test_fifo_delay_samples_match():
    for block in (8, 64, 176, 192, 441):
        for n in list(range(1, 300)) + [480, 512, 1000, 1024, 4096]:
            assert R.fifo_delay_samples(n, block) == fifo_delay_samples(n, block), (n, block)
    for fs in (16000, 44100, 48000):
        pe, re = NullynEngine(fs=fs), R.RustEngine(fs=fs)
        assert re.block == pe.block
        for n in (64, 128, 256, 441, 1000):
            for with_ref in (True, False):
                assert re.fifo_delay_samples(n, with_ref) == pe.fifo_delay_samples(n, with_ref)
    with pytest.raises(ValueError):
        R.fifo_delay_samples(0, 192)


@needs_lib
def test_soundcheck_identifies_the_path_like_python():
    """Sound check: probe noise out, then a cancelled path.

    The probe comes from a different random generator than NumPy's, so the
    outputs are compared by what the sound check achieves (ERLE on a fixed
    path right after it), not sample by sample.
    """
    fs = 16000
    sc = 1.0
    delay = int(round(12e-3 * fs))
    b, a, sos = _path_filter(1250.0, fs)
    h = _impulse_response(b, a, sos, delay, int(0.25 * fs), fs)
    rng = np.random.default_rng(5)
    after = 0.1 * rng.standard_normal(int(0.25 * fs))

    def run(eng):
        B = eng.block
        n_sc = int(round(sc * fs / B)) * B
        spk = np.zeros(n_sc + len(after) + len(h))
        probe = []
        for i in range(0, n_sc, B):
            mic = np.convolve(spk[:i + B], h)[i:i + B]
            ref = spk[i - B:i] if i >= B else np.zeros(B)
            y = eng.process(mic, ref)
            spk[i:i + B] = y
            probe.append(y)
        probe = np.concatenate(probe)
        spk[n_sc:n_sc + len(after)] = after
        res = []
        for i in range(n_sc, n_sc + len(after) - B + 1, B):
            mic = np.convolve(spk[:i + B], h)[i:i + B]
            y = eng.process(mic, spk[i - B:i])
            res.append((y, mic))
        e = np.concatenate([r[0] for r in res])
        m = np.concatenate([r[1] for r in res])
        return probe, 10 * np.log10(np.mean(m ** 2) / np.mean(e ** 2))

    probe_r, erle_r = run(R.RustEngine(fs=fs, mode="closedloop", soundcheck_s=sc, fallback=False))
    probe_p, erle_p = run(NullynEngine(fs=fs, mode="closedloop", soundcheck_s=sc, fallback=False))
    assert np.std(probe_r) == pytest.approx(0.05, rel=0.1)
    assert np.std(probe_p) == pytest.approx(0.05, rel=0.1)
    assert erle_p > 10 and erle_r > 10
    assert abs(erle_r - erle_p) < 3.0, (erle_r, erle_p)

    # Same seed, same probe; another seed, another probe.
    a1 = R.RustEngine(fs=fs, mode="closedloop", soundcheck_s=sc).process(np.zeros(64), np.zeros(64))
    a2 = R.RustEngine(fs=fs, mode="closedloop", soundcheck_s=sc).process(np.zeros(64), np.zeros(64))
    a3 = R.RustEngine(fs=fs, mode="closedloop", soundcheck_s=sc, probe_seed=1).process(
        np.zeros(64), np.zeros(64))
    np.testing.assert_array_equal(a1, a2)
    assert not np.array_equal(a1, a3)


@needs_lib
def test_bad_configuration_is_rejected():
    for kw in (dict(fs=0), dict(fs=float("nan")), dict(soundcheck_s=-1.0), dict(block_ms=0.0)):
        with pytest.raises(ValueError):
            R.RustEngine(**kw)
    with pytest.raises(KeyError):
        R.RustEngine(mode="closeloop")
    with pytest.raises(KeyError):
        R.RustEngine(detector="nullyn_v9")
    eng = R.RustEngine(fs=16000)
    with pytest.raises(ValueError):
        eng.process(np.zeros(64), np.zeros(32))
