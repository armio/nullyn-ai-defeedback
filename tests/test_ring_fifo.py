"""Issue #20: ring FIFOs and the N=B fast path stay within 1e-12 of v0.4.4."""
import numpy as np
import pytest

from nullyn.engine import NullynEngine, _mono
from nullyn.features import SideChain
from nullyn.notch import NullynV0


def _process_v044(self, mic_block, ref_block=None):
    """Verbatim NullynEngine.process from v0.4.4 (concatenate FIFOs)."""
    mic = _mono(mic_block, "mic_block")
    n = len(mic)
    use_afc = self.afc is not None and (
        self.mode == "closedloop" or (self.mode == "auto" and ref_block is not None) or self._have_ref
    )
    if self.mode == "closedloop" and self.afc is None:
        raise RuntimeError("closed-loop mode requested but nullyn.closedloop is missing")
    if not use_afc:
        return self.notch.process(mic)

    if ref_block is not None:
        ref = _mono(ref_block, "ref_block")
        if len(ref) != n:
            raise ValueError(
                f"ref_block length ({len(ref)}) must match mic_block length ({n})"
            )
        self._have_ref = True
    else:
        ref = np.zeros(n)

    self._in_m = np.concatenate([self._in_m, mic])
    self._in_r = np.concatenate([self._in_r, ref])
    produced = []
    B = self.block
    while len(self._in_m) >= B:
        m = self._in_m[:B]
        r = self._in_r[:B]
        self._in_m = self._in_m[B:]
        self._in_r = self._in_r[B:]
        y = self.afc.process(m)
        self.afc.push_ref(r)
        produced.append(y)
    if produced:
        self._out = np.concatenate([self._out, *produced])
    if len(self._out) < n:
        out = np.concatenate([np.zeros(n - len(self._out)), self._out])
        self._out = np.zeros(0)
        return out
    out = self._out[:n]
    self._out = self._out[n:]
    return out


class _LegacyEngine(NullynEngine):
    def reset(self):
        self.notch.reset()
        if self.afc is not None:
            self.afc.reset()
        self._in_m = np.zeros(0)
        self._in_r = np.zeros(0)
        self._have_ref = False
        self._out = np.zeros(0)

    process = _process_v044


def _push_v044(self, x):
    """Verbatim SideChain.push from v0.4.4 (concatenate + copy the window)."""
    out = []
    x = np.asarray(x, dtype=float).reshape(-1)
    if x.size == 0:
        return out
    work = np.concatenate([self.buf, x])
    n = len(x)
    first = self.hop - self.pending
    if first <= n:
        for k in range(first, n + 1, self.hop):
            self.buf = work[k:k + self.nfft].copy()
            out.append(self.analyze())
        last_k = first + ((n - first) // self.hop) * self.hop
        self.pending = n - last_k
    else:
        self.pending += n
    self.buf = work[-self.nfft:].copy()
    return out


class _LegacySideChain(SideChain):
    def reset(self):
        super().reset()
        # The parent reset also clears the ring; the legacy push uses self.buf.
        self.buf = np.zeros(self.nfft)

    push = _push_v044


def _notch_process_v044(self, x):
    """Verbatim NotchSuppressor.process from v0.4.4 (concatenate chunks)."""
    x = np.asarray(x, dtype=float).reshape(-1)
    if x.size == 0:
        return x
    outs = []
    i = 0
    while i < len(x):
        until_frame = self.sc.hop - self.sc.pending
        if until_frame <= 0:
            until_frame = self.sc.hop
        n = min(len(x) - i, until_frame)
        outs.append(self._consume(x[i:i + n]))
        i += n
    return np.concatenate(outs)


def _tone(fs, seconds, hz, amp=0.2, seed=0):
    t = np.arange(int(seconds * fs)) / fs
    rng = np.random.default_rng(seed)
    return amp * np.sin(2 * np.pi * hz * t) + 0.01 * rng.standard_normal(t.size)


@pytest.mark.parametrize("n", [1, 64, 128, 192, 256, 384, 1000, 3072])
def test_engine_matches_legacy_fifo(n):
    fs = 48000
    kw = dict(fs=fs, mode="closedloop", soundcheck_s=0.0, fallback=False)
    new, ref = NullynEngine(**kw), _LegacyEngine(**kw)
    mic = _tone(fs, 0.4, 1100, seed=20)
    spk = 0.3 * _tone(fs, 0.4, 1100, seed=21)
    a, b = [], []
    for i in range(0, len(mic) - len(mic) % n, n):
        a.append(new.process(mic[i:i + n], spk[i:i + n]))
        b.append(ref.process(mic[i:i + n], spk[i:i + n]))
    ya, yb = np.concatenate(a), np.concatenate(b)
    np.testing.assert_allclose(ya, yb, rtol=0, atol=1e-12)


def test_engine_fast_path_matches_legacy_at_block_size():
    fs = 48000
    kw = dict(fs=fs, mode="closedloop", soundcheck_s=0.0, fallback=False)
    new, ref = NullynEngine(**kw), _LegacyEngine(**kw)
    assert new.block == 192
    mic = _tone(fs, 0.25, 900, seed=22)
    spk = 0.3 * _tone(fs, 0.25, 900, seed=23)
    a, b = [], []
    for i in range(0, len(mic) - len(mic) % 192, 192):
        a.append(new.process(mic[i:i + 192], spk[i:i + 192]))
        b.append(ref.process(mic[i:i + 192], spk[i:i + 192]))
    np.testing.assert_allclose(np.concatenate(a), np.concatenate(b), rtol=0, atol=1e-12)


@pytest.mark.parametrize("fs,step", [(16000, 64), (48000, 192), (48000, 100), (16000, 1024)])
def test_sidechain_push_matches_legacy(fs, step):
    new, ref = SideChain(fs), _LegacySideChain(fs)
    x = _tone(fs, 0.5, 1250, amp=0.3, seed=fs)
    n_frames = 0
    for i in range(0, len(x), step):
        a, b = new.push(x[i:i + step]), ref.push(x[i:i + step])
        assert len(a) == len(b)
        for fa, fb in zip(a, b):
            assert [c["k"] for c in fa] == [c["k"] for c in fb]
            for ca, cb in zip(fa, fb):
                n_frames += 1
                assert abs(ca["f"] - cb["f"]) <= 1e-12
                np.testing.assert_allclose(ca["x"], cb["x"], rtol=0, atol=1e-12)
    assert n_frames > 5


def test_notch_process_matches_legacy_concat():
    fs = 16000
    new, ref = NullynV0(fs=fs), NullynV0(fs=fs)
    ref.process = _notch_process_v044.__get__(ref, NullynV0)
    x = _tone(fs, 0.4, 1400, amp=0.25, seed=7)
    ya = new.process(x)
    yb = ref.process(x)
    np.testing.assert_allclose(ya, yb, rtol=0, atol=1e-12)
    # also mixed callback sizes
    new.reset(); ref.reset()
    ref.process = _notch_process_v044.__get__(ref, NullynV0)
    parts_a, parts_b = [], []
    for n in (64, 128, 13, 256, 192):
        pass
    i = 0
    sizes = [64, 128, 13, 256, 192, 1000]
    s = 0
    while i < len(x):
        n = sizes[s % len(sizes)]
        sl = x[i:i + n]
        parts_a.append(new.process(sl))
        parts_b.append(ref.process(sl))
        i += n
        s += 1
    np.testing.assert_allclose(np.concatenate(parts_a), np.concatenate(parts_b), rtol=0, atol=1e-12)
