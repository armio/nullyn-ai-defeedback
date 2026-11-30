"""Issue #25: precomputed constants leave the engine output unchanged.

The fingerprint was recorded with v0.4.7 (before the change) on the
development box. The tolerance allows for BLAS/CPU rounding differences on
other machines; on the recording machine the match is exact.
"""
from pathlib import Path

import numpy as np
import pytest

import _golden_afc as g
from nullyn.closedloop import ClosedLoopAFC

_GOLD = np.load(Path(__file__).parent / "data" / "golden_afc_v047.npz")


@pytest.mark.parametrize("fs,seconds", g.CASES)
def test_engine_output_matches_v047(fs, seconds):
    fp = g.fingerprint(g.run(fs, seconds))
    np.testing.assert_allclose(fp, _GOLD[f"fs{fs}"], rtol=0, atol=1e-9)


def test_threshold_cache_follows_attribute_changes():
    afc = ClosedLoopAFC(fs=16000, fallback=False, soundcheck_s=0.0)
    assert afc._db_ratio("erle_drop_db") == 10 ** (afc.erle_drop_db / 10.0)
    afc.erle_drop_db = 3.0
    assert afc._db_ratio("erle_drop_db") == 10 ** (3.0 / 10.0)
    assert afc._db_ratio("prefer_slow_db") == 10 ** (afc.prefer_slow_db / 10.0)


def test_lag_window_matches_inline_expression():
    afc = ClosedLoopAFC(fs=48000, fallback=False, soundcheck_s=0.0)
    ref = np.exp(-0.5 * (0.01 * np.arange(afc.ord + 1)) ** 2)
    assert np.array_equal(afc._lag_win, ref)
