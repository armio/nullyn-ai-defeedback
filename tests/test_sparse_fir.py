"""Issue #22: the LPC + 2-tap cascade matches the dense prewhitening FIR."""
import numpy as np
import pytest

from nullyn.closedloop import ClosedLoopAFC
from nullyn.closedloop import afc as afc_mod


def _fir_dense(self, x, st):
    """Verbatim v0.4.5 _fir (dense A_f convolution)."""
    z = np.concatenate([st, x])
    n = len(self.Af) - 1
    y = np.convolve(z[len(st) - n:], self.Af, "valid")
    return y, z[-len(st):]


class _Dense(ClosedLoopAFC):
    _fir = _fir_dense


def _pulse_signal(fs, seconds, f0, seed):
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    x = np.zeros(n)
    period = int(round(fs / f0))
    x[::period] = 1.0
    # voiced-like: pulse train through a short resonator, plus a little noise
    h = np.exp(-np.arange(64) / 12.0) * np.cos(2 * np.pi * 700 / fs * np.arange(64))
    return 0.2 * np.convolve(x, h)[:n] + 0.002 * rng.standard_normal(n)


@pytest.mark.parametrize("fs,f0", [(48000, 80.0), (48000, 60.0), (48000, 200.0), (16000, 80.0)])
def test_cascade_matches_dense(fs, f0):
    a = ClosedLoopAFC(fs=fs, fallback=False, soundcheck_s=0.0)
    b = _Dense(fs=fs, fallback=False, soundcheck_s=0.0)
    mic = _pulse_signal(fs, 1.5, f0, seed=1)
    spk = _pulse_signal(fs, 1.5, f0, seed=2)
    B = a.B
    used = 0
    for i in range(0, len(mic) - B + 1, B):
        ya = a.process(mic[i:i + B]); a.push_ref(spk[i:i + B])
        yb = b.process(mic[i:i + B]); b.push_ref(spk[i:i + B])
        np.testing.assert_allclose(ya, yb, rtol=0, atol=1e-12)
        used += a._casc is not None
    np.testing.assert_allclose(a.W, b.W, rtol=0, atol=1e-12)
    if fs == 16000:
        assert used == 0  # 16 kHz lags never reach the cascade threshold
    elif f0 < 100:
        assert used > 0  # 48 kHz lags of 600-800 samples use the cascade


def test_threshold_is_above_16k_lag_range():
    a = ClosedLoopAFC(fs=16000, fallback=False, soundcheck_s=0.0)
    assert a.lag_max < afc_mod._CASCADE_MIN_LAG
