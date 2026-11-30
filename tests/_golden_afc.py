"""Shared driver for the issue #25 golden-output test."""
import numpy as np

from nullyn.engine import NullynEngine

CASES = [(16000, 1.5), (48000, 1.5)]


def run(fs, seconds, seed=25):
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    t = np.arange(n) / fs
    spk = 0.1 * rng.standard_normal(n) + 0.2 * np.sin(2 * np.pi * 110 * t)
    # crude feedback path: delayed, filtered speaker plus a growing tone
    h = np.zeros(400); h[37] = 0.5; h[120] = -0.2; h[333] = 0.1
    mic = np.convolve(spk, h)[:n] + 0.01 * rng.standard_normal(n)
    mic += 0.3 * np.minimum(1, t / seconds * 2) * np.sin(2 * np.pi * 1250 * t)
    eng = NullynEngine(fs=fs, mode="closedloop", soundcheck_s=0.25, tracking=True)
    B = eng.block
    out = [eng.process(mic[i:i + B], spk[i:i + B]) for i in range(0, n - n % B, B)]
    return np.concatenate(out)


def fingerprint(y):
    """Every 61st sample plus the last 64, and the RMS: small enough to commit."""
    return np.concatenate([y[::61], y[-64:], [np.sqrt(np.mean(y * y))]])
