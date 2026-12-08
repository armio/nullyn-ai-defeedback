"""Streaming Nullyn AI engine: ``process(mic_block, ref_block=None)``."""

from __future__ import annotations

import numpy as np

from ._accel import warmup as _accel_warmup
from .constants import DEFAULT_BLOCK_MS, RESEARCH_FS
from .notch import ClassicNotch, NullynV0


def _mono(x, name):
    x = np.asarray(x, dtype=float)
    if x.ndim == 2:
        if x.shape[1] == 1:
            x = x[:, 0]
        else:
            raise ValueError(f"{name} must be a mono vector; got shape {x.shape}")
    elif x.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array; got shape {x.shape}")
    return x


def _finite_or_zero(x):
    """``(x, n_bad)``: ``x`` itself when every sample is finite, else a copy with
    NaN / +-Inf replaced by 0.0 (issue #69).

    One non-finite sample would otherwise poison the canceller state (FFT
    history and filter update) and every later block would be NaN. The
    finite-input path costs one ``isfinite().all()`` (~0.7 us for 192 samples)
    and returns ``x`` untouched, so its output is bit-identical to before.
    """
    ok = np.isfinite(x)
    if ok.all():
        return x, 0
    x = x.copy()
    x[~ok] = 0.0
    return x, int(ok.size - np.count_nonzero(ok))


def fifo_delay_samples(n, block):
    """Samples of delay the closed-loop FIFO adds for callback blocks of ``n``.

    With a reference, the canceller runs on fixed blocks of ``block`` samples.
    If ``n`` is a multiple of ``block`` every callback is processed in place
    and nothing is added; otherwise the engine has to hold samples back and
    pads the start of the output with zeros. Exact for the FIFO in
    :meth:`NullynEngine.process` (no measurement involved).
    """
    n, block = int(n), int(block)
    if n <= 0 or block <= 0:
        raise ValueError("n and block must be positive")
    pending_in = 0
    ready = 0
    zeros = 0
    # The pattern repeats every lcm(n, block) samples; two periods settle it.
    from math import lcm
    calls = 2 * lcm(n, block) // n + 2
    for _ in range(calls):
        pending_in += n
        k = pending_in // block
        pending_in -= k * block
        ready += k * block
        if ready < n:
            zeros += n - ready
            ready = 0
        else:
            ready -= n
    return zeros


class NullynEngine:
    """Block-based streaming processor for the Nullyn AI algorithm.

    Parameters
    ----------
    fs : float
        Sample rate in Hz.
    mode : {'auto', 'notch', 'closedloop'}
        ``auto`` uses the closed-loop canceller when a reference block is
        supplied, and the notch layer alone otherwise. ``notch`` never uses
        the canceller. ``closedloop`` requires ``nullyn.closedloop`` and a
        reference block on every call (zeros may be passed until the
        speaker feed is connected).
    detector : {'nullyn_v0', 'nullyn_v0.1', 'classic'}
        Howl detector that steers the notch bank.
    soundcheck_s : float
        If greater than zero, the closed-loop canceller starts in sound-check
        mode (probe noise + path identification) for this many seconds.
    """

    def __init__(self, fs=48000, mode="auto", detector="nullyn_v0",
                 soundcheck_s=0.0, block_ms=DEFAULT_BLOCK_MS, **kw):
        self.fs = float(fs)
        self.mode = mode
        self.detector_name = detector
        self.block_ms = float(block_ms)
        self.block = max(8, int(round(self.block_ms * 1e-3 * self.fs)))
        self.notch = self._make_detector(detector, kw)
        self.afc = None
        if mode in ("auto", "closedloop"):
            try:
                from .closedloop import ClosedLoopAFC
            except ImportError as exc:
                if mode == "closedloop":
                    raise ImportError(
                        "nullyn.closedloop is not available. Use mode='notch' "
                        "or restore the closedloop package."
                    ) from exc
            else:
                fallback = kw.pop("fallback", True)
                self.afc = ClosedLoopAFC(
                    fs=self.fs,
                    detector=self.notch if fallback else None,
                    fallback=fallback,
                    soundcheck_s=soundcheck_s,
                    block_ms=self.block_ms,
                    **{k: v for k, v in kw.items() if k in (
                        "P", "mu", "lpc_order", "lpc_every", "lpc_win", "pem",
                        "delta_rel", "adapt", "ltp", "mu_id", "probe_rms",
                        "probe_seed", "out_fs", "ref_fs", "tracking", "mu_fast",
                        "erle_drop_db", "leak_on_change", "change_hang_blocks",
                        "prefer_slow_db", "copy_fast_after",
                        "notch_thr_unreliable", "notch_need_unreliable",
                    )},
                )
                self.block = self.afc.B
        self.reset()
        _accel_warmup()

    def _make_detector(self, detector, kw):
        bank_kw = {k: kw[k] for k in (
            "max_notches", "q", "first_db", "step_db", "min_db", "hold_s", "release_db_per_s",
        ) if k in kw}
        name = str(detector).lower()
        if name in ("classic", "classic_notch"):
            return ClassicNotch(fs=self.fs, **bank_kw)
        if name in ("nullyn_v0", "v0"):
            return NullynV0(model="v0", fs=self.fs, **bank_kw)
        if name in ("nullyn_v0.1", "v0.1", "nullyn_v0_1"):
            proc = NullynV0(model="v0.1", fs=self.fs, **bank_kw)
            proc.name = "nullyn_v0.1"
            return proc
        raise KeyError(f"unknown detector {detector!r}")

    def fifo_delay_samples(self, n, with_reference=True):
        """Added delay in samples for callback blocks of ``n`` (0 is best).

        Notch-only processing never buffers, so the delay is 0 for any ``n``.
        """
        if self.afc is None or not (with_reference or self.mode == "closedloop"):
            return 0
        return fifo_delay_samples(n, self.block)

    def reset(self):
        self.notch.reset()
        if self.afc is not None:
            self.afc.reset()
        B = self.block
        # Leftover input is packed at the front of these B-sample buffers
        # (issue #20). Leftover output is packed at the front of _out and
        # grows only if a call produces more than the leftover can hold.
        self._in_m = np.zeros(B)
        self._in_r = np.zeros(B)
        self._in_n = 0
        self._blk_m = np.empty(B)
        self._blk_r = np.empty(B)
        self._have_ref = False
        self._out = np.zeros(max(4 * B, 1024))
        self._out_n = 0
        self._nonfinite = 0

    def stats(self):
        if self.afc is not None:
            d = dict(self.afc.stats())
            d["mode"] = "closedloop" if self._have_ref or self.mode == "closedloop" else "notch"
        else:
            d = dict(self.notch.stats())
            d["mode"] = "notch"
        d["nonfinite_samples"] = self._nonfinite
        return d

    def process(self, mic_block, ref_block=None):
        """Process a block of microphone samples.

        Parameters
        ----------
        mic_block : array-like, shape (n,)
            Microphone (or channel-insert) samples.
        ref_block : array-like, shape (n,), optional
            Speaker-feed reference, same length as ``mic_block``. When
            omitted, only the notch layer runs (in ``auto`` / ``notch``
            modes).

        Returns
        -------
        ndarray, shape (n,)
            Processed samples, the same length as ``mic_block``.
        """
        mic, bad = _finite_or_zero(_mono(mic_block, "mic_block"))
        self._nonfinite += bad
        n = len(mic)
        use_afc = self.afc is not None and (
            self.mode == "closedloop" or (self.mode == "auto" and ref_block is not None) or self._have_ref
        )
        if self.mode == "closedloop" and self.afc is None:
            raise RuntimeError("closed-loop mode requested but nullyn.closedloop is missing")
        if not use_afc:
            # Notch layer accepts any length; emit immediately with no extra delay.
            return self.notch.process(mic)

        if ref_block is not None:
            ref, bad = _finite_or_zero(_mono(ref_block, "ref_block"))
            self._nonfinite += bad
            if len(ref) != n:
                raise ValueError(
                    f"ref_block length ({len(ref)}) must match mic_block length ({n})"
                )
            self._have_ref = True
        else:
            ref = np.zeros(n)

        B = self.block
        # Zero-copy path when the callback is one AFC block and the FIFOs
        # are empty (issue #20): the canceller does not mutate its inputs.
        if n == B and self._in_n == 0 and self._out_n == 0:
            y = self.afc.process(mic)
            self.afc.push_ref(ref)
            return y

        produced_len = B * ((self._in_n + n) // B)
        out = np.empty(n, dtype=float)
        if self._out_n + produced_len < n:
            n_zeros = n - self._out_n - produced_len
            out[:n_zeros] = 0.0
            if self._out_n:
                out[n_zeros:n_zeros + self._out_n] = self._out[:self._out_n]
            pos = n_zeros + self._out_n
            self._out_n = 0
            self._drain_afc(mic, ref, out, pos)
            return out

        pos = 0
        if self._out_n:
            take = min(self._out_n, n)
            out[:take] = self._out[:take]
            if take < self._out_n:
                rem = self._out_n - take
                self._out[:rem] = self._out[take:self._out_n]
                self._out_n = rem
            else:
                self._out_n = 0
            pos = take
        self._drain_afc(mic, ref, out, pos)
        return out

    def _drain_afc(self, mic, ref, out, pos):
        """Append mic/ref to leftover input, process full AFC blocks."""
        B = self.block
        i = 0
        n = len(mic)
        if self._in_n:
            need = B - self._in_n
            if n < need:
                self._in_m[self._in_n:self._in_n + n] = mic
                self._in_r[self._in_n:self._in_n + n] = ref
                self._in_n += n
                return
            self._blk_m[:self._in_n] = self._in_m[:self._in_n]
            self._blk_m[self._in_n:] = mic[:need]
            self._blk_r[:self._in_n] = self._in_r[:self._in_n]
            self._blk_r[self._in_n:] = ref[:need]
            y = self.afc.process(self._blk_m)
            self.afc.push_ref(self._blk_r)
            pos = self._write_out(y, out, pos)
            self._in_n = 0
            i = need
        while i + B <= n:
            y = self.afc.process(mic[i:i + B])
            self.afc.push_ref(ref[i:i + B])
            pos = self._write_out(y, out, pos)
            i += B
        rem = n - i
        if rem:
            self._in_m[:rem] = mic[i:]
            self._in_r[:rem] = ref[i:]
            self._in_n = rem

    def _write_out(self, y, out, pos):
        room = len(out) - pos
        n = len(y)
        if room >= n:
            out[pos:pos + n] = y
            return pos + n
        if room > 0:
            out[pos:] = y[:room]
            self._out_append(y[room:])
            return len(out)
        self._out_append(y)
        return pos

    def _out_append(self, y):
        n = len(y)
        need = self._out_n + n
        if need > len(self._out):
            new = np.empty(max(need, 2 * len(self._out)))
            new[:self._out_n] = self._out[:self._out_n]
            self._out = new
        self._out[self._out_n:self._out_n + n] = y
        self._out_n += n
