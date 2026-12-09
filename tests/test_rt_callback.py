"""RtCallback and `nullyn rt` input validation (issue #71), plus `nullyn process --ref`."""
import sys
import types

import numpy as np
import pytest

from nullyn import cli
from nullyn.engine import NullynEngine
from nullyn.rt import RtCallback


class _EchoEngine:
    """Returns mic (+ ref) as a new array; enough to check routing."""

    def __init__(self):
        self.calls = []

    def process(self, mic, ref=None):
        self.calls.append((mic.shape[0], None if ref is None else ref.shape[0]))
        y = np.array(mic, dtype=np.float64)
        if ref is not None:
            y = y + ref
        return y


class _Status:
    def __init__(self, **kw):
        self.input_overflow = kw.get("input_overflow", False)
        self.input_underflow = kw.get("input_underflow", False)
        self.output_overflow = kw.get("output_overflow", False)
        self.output_underflow = kw.get("output_underflow", False)

    def __bool__(self):
        return any((self.input_overflow, self.input_underflow,
                    self.output_overflow, self.output_underflow))


def _block(n, ch, seed=0):
    return np.random.default_rng(seed).standard_normal((n, ch)).astype(np.float32)


@pytest.mark.parametrize("kw", [dict(mic_ch=0), dict(mic_ch=-1), dict(ref_ch=0), dict(out_ch=0)])
def test_rejects_channels_below_one(kw):
    with pytest.raises(ValueError, match="1-based"):
        RtCallback(_EchoEngine(), 64, **kw)


@pytest.mark.parametrize("bs", [0, -64])
def test_rejects_non_positive_blocksize(bs):
    with pytest.raises(ValueError, match="blocksize"):
        RtCallback(_EchoEngine(), bs)


def test_routes_mic_ref_and_output_channels():
    n = 32
    cb = RtCallback(_EchoEngine(), n, mic_ch=3, ref_ch=1, out_ch=2)
    ind = _block(n, 3)
    outd = np.full((n, 2), 7.0, dtype=np.float32)
    cb(ind, outd, n, None, None)
    expect = ind[:, 2].astype(np.float64) + ind[:, 0].astype(np.float64)
    np.testing.assert_allclose(outd[:, 1], expect.astype(np.float32))
    assert not outd[:, 0].any()


def test_short_frames_use_a_prefix_of_the_buffers():
    n = 64
    eng = _EchoEngine()
    cb = RtCallback(eng, n, mic_ch=1, ref_ch=2, out_ch=1)
    ind = _block(n, 2)
    outd = np.full((n, 1), 7.0, dtype=np.float32)
    cb(ind[:40], outd, 40, None, None)
    assert eng.calls[-1] == (40, 40)
    np.testing.assert_allclose(outd[:40, 0], (ind[:40, 0].astype(np.float64) + ind[:40, 1]).astype(np.float32))


def test_oversize_frames_do_not_raise_and_match_engine():
    """Frames > blocksize used to raise ValueError in np.copyto (#71)."""
    n, big = 64, 150
    fs = 16000
    eng_cb = NullynEngine(fs=fs, mode="closedloop", soundcheck_s=0.0, fallback=False)
    eng_ref = NullynEngine(fs=fs, mode="closedloop", soundcheck_s=0.0, fallback=False)
    cb = RtCallback(eng_cb, n, mic_ch=1, ref_ch=2, out_ch=1)
    for i, frames in enumerate([n, big, n, big, 30, n]):
        ind = _block(frames, 2, seed=i)
        outd = np.zeros((frames, 1), dtype=np.float32)
        cb(ind, outd, frames, None, None)
        y = eng_ref.process(ind[:, 0].astype(np.float64), ind[:, 1].astype(np.float64))
        np.testing.assert_array_equal(outd[:, 0], y.astype(np.float32))
    assert cb.mic.shape[0] == big and cb.ref.shape[0] == big
    assert cb._tn == 6


def test_xrun_counters():
    n = 16
    cb = RtCallback(_EchoEngine(), n)
    ind = _block(n, 1)
    outd = np.zeros((n, 1), dtype=np.float32)
    for st in (_Status(input_overflow=True), _Status(input_underflow=True),
               _Status(output_underflow=True), _Status(), None):
        cb(ind, outd, n, None, st)
    assert cb.xruns == {"i": 2, "o": 1}


def test_last_times_ring_wraps_in_order():
    cb = RtCallback(_EchoEngine(), 8, timing_ring=5)
    assert cb.last_times().shape == (0,)
    ind = _block(8, 1)
    outd = np.zeros((8, 1), dtype=np.float32)
    for _ in range(3):
        cb(ind, outd, 8, None, None)
    assert cb.last_times().shape == (3,)
    assert cb.last_times(2).shape == (2,)
    for _ in range(4):
        cb(ind, outd, 8, None, None)
    # Overwrite the ring with known values to check order after wrap.
    cb.times[:] = np.arange(5.0)
    cb._t, cb._tn = 2, 5  # next write slot 2 -> oldest is slot 2
    np.testing.assert_array_equal(cb.last_times(), [2.0, 3.0, 4.0, 0.0, 1.0])
    np.testing.assert_array_equal(cb.last_times(3), [4.0, 0.0, 1.0])
    np.testing.assert_array_equal(cb.last_times(2), [0.0, 1.0])
    np.testing.assert_array_equal(cb.last_times(99), [2.0, 3.0, 4.0, 0.0, 1.0])


@pytest.mark.parametrize("argv", [["--mic-channel", "0"], ["--ref-channel", "0"],
                                  ["--output-channel", "-1"]])
def test_cli_rt_rejects_channel_zero_before_opening_devices(argv, monkeypatch):
    fake = types.SimpleNamespace(
        query_devices=lambda *a, **k: pytest.fail("devices queried before validation"),
        Stream=lambda *a, **k: pytest.fail("stream opened"),
        default=types.SimpleNamespace(device=(0, 0)),
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    with pytest.raises(SystemExit, match="1-based"):
        cli.main(["rt", *argv])


def test_validate_channels_accepts_valid():
    cli.validate_channels(1, None, 1)
    cli.validate_channels(2, 1, 4)


def test_cli_process_with_reference(tmp_path):
    sf = pytest.importorskip("soundfile")
    fs = 16000
    rng = np.random.default_rng(3)
    mic = 0.1 * rng.standard_normal(fs // 2 + 37)
    ref = 0.1 * rng.standard_normal(fs // 2 + 100)  # longer: trimmed to mic length
    sf.write(tmp_path / "mic.wav", mic, fs, subtype="FLOAT")
    sf.write(tmp_path / "ref.wav", ref, fs, subtype="FLOAT")
    out = tmp_path / "out.wav"
    rc = cli.main(["process", str(tmp_path / "mic.wav"), "-o", str(out), "--ref", str(tmp_path / "ref.wav"),
                   "--mode", "closedloop"])
    assert rc == 0
    y, fs_out = sf.read(out)
    assert fs_out == fs and y.shape == (mic.shape[0],) and np.isfinite(y).all()


def test_cli_process_rejects_reference_rate_mismatch(tmp_path):
    sf = pytest.importorskip("soundfile")
    sf.write(tmp_path / "mic.wav", np.zeros(1600), 16000)
    sf.write(tmp_path / "ref.wav", np.zeros(4800), 48000)
    with pytest.raises(SystemExit, match="does not match"):
        cli.main(["process", str(tmp_path / "mic.wav"), "-o", str(tmp_path / "o.wav"),
                  "--ref", str(tmp_path / "ref.wav")])
