"""Non-finite input samples must not poison the engine (issue #69)."""
import numpy as np
import pytest

from nullyn import NullynEngine
from nullyn.engine import _finite_or_zero

FS = 16000


def _blocks(n_blocks, block, seed=0):
    rng = np.random.default_rng(seed)
    return [(0.05 * rng.standard_normal(block), 0.05 * rng.standard_normal(block))
            for _ in range(n_blocks)]


def test_finite_input_is_returned_untouched():
    x = np.linspace(-1, 1, 64)
    y, n_bad = _finite_or_zero(x)
    assert y is x and n_bad == 0


def test_huge_finite_input_is_not_altered():
    # x.dot(x) would overflow to inf here, but every sample is finite.
    x = np.full(8, 1e200)
    y, n_bad = _finite_or_zero(x)
    assert y is x and n_bad == 0


def test_nonfinite_samples_are_zeroed_on_a_copy():
    x = np.array([0.1, np.nan, 0.2, np.inf, -np.inf, 0.3])
    orig = x.copy()
    y, n_bad = _finite_or_zero(x)
    assert n_bad == 3
    assert np.array_equal(y, [0.1, 0.0, 0.2, 0.0, 0.0, 0.3])
    assert np.array_equal(x, orig, equal_nan=True)  # caller's array untouched


@pytest.mark.parametrize("mode", ["notch", "closedloop", "auto"])
def test_one_bad_sample_does_not_poison_later_blocks(mode):
    eng = NullynEngine(fs=FS, mode=mode, detector="classic")
    block = eng.block
    for i, (mic, ref) in enumerate(_blocks(120, block)):
        if i == 40:
            mic[5] = np.nan
        if i == 41:
            ref[3] = np.inf
        if i == 42:
            mic[0] = -np.inf
        y = eng.process(mic, ref if mode != "notch" else None)
        assert np.all(np.isfinite(y)), f"non-finite output at block {i} ({mode})"
    assert eng.stats()["nonfinite_samples"] == (3 if mode != "notch" else 2)


def test_bad_blocks_match_the_same_audio_with_zeros():
    fs = FS
    a = NullynEngine(fs=fs, mode="closedloop", detector="classic")
    b = NullynEngine(fs=fs, mode="closedloop", detector="classic")
    for i, (mic, ref) in enumerate(_blocks(80, a.block, seed=3)):
        mic_z = mic.copy()
        if i == 30:
            mic[7] = np.nan
            mic_z[7] = 0.0
            ref_bad = ref.copy()
            ref_bad[2] = np.inf
            ref_z = ref.copy()
            ref_z[2] = 0.0
        else:
            ref_bad, ref_z = ref, ref
        assert np.array_equal(a.process(mic, ref_bad), b.process(mic_z, ref_z))


def test_finite_stream_output_is_unchanged_and_counts_zero():
    eng = NullynEngine(fs=FS, mode="closedloop", detector="classic")
    for mic, ref in _blocks(20, eng.block, seed=5):
        assert np.all(np.isfinite(eng.process(mic, ref)))
    assert eng.stats()["nonfinite_samples"] == 0


def test_reset_clears_the_counter():
    eng = NullynEngine(fs=FS, mode="notch", detector="classic")
    x = np.zeros(eng.block)
    x[0] = np.nan
    eng.process(x)
    assert eng.stats()["nonfinite_samples"] == 1
    eng.reset()
    assert eng.stats()["nonfinite_samples"] == 0
