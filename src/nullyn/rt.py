"""Real-time PortAudio callback helpers (issue #17).

The DSP itself lives in :class:`nullyn.engine.NullynEngine`. This module
only deals with callback hygiene: preallocated float64 I/O buffers, a
fixed-size timing ring, and best-effort process hints.
"""
from __future__ import annotations

import os
import time

import numpy as np

# Trailing window of callback durations, in seconds. 4096 blocks is about
# 16 s at the 4 ms engine block; the 1 Hz status line uses the last 200.
TIMING_RING = 4096


class RtCallback:
    """Allocation-light sounddevice callback around an already-built engine.

    Preallocates float64 mic/ref buffers and a fixed timing ring so the
    callback does not ``astype`` a strided float32 column, ``append`` to an
    unbounded list, or allocate a fresh output zero-fill each block.
    """

    def __init__(self, engine, blocksize, mic_ch=1, ref_ch=None, out_ch=1,
                 timing_ring=TIMING_RING):
        self.engine = engine
        self.blocksize = int(blocksize)
        if self.blocksize < 1:
            raise ValueError(f"blocksize must be >= 1, got {blocksize!r}")
        # Channels are 1-based. 0 or a negative number would otherwise become
        # a negative index and silently pick the last channel (issue #71).
        for label, ch in (("mic_ch", mic_ch), ("ref_ch", ref_ch), ("out_ch", out_ch)):
            if ch is not None and int(ch) < 1:
                raise ValueError(f"{label} is 1-based and must be >= 1, got {ch!r}")
        self.mic_i = int(mic_ch) - 1
        self.ref_i = None if ref_ch is None else int(ref_ch) - 1
        self.out_i = int(out_ch) - 1
        self.mic = np.empty(self.blocksize, dtype=np.float64)
        self.ref = np.empty(self.blocksize, dtype=np.float64)
        self.times = np.zeros(int(timing_ring), dtype=np.float64)
        self._t = 0
        self._tn = 0
        self.xruns = {"i": 0, "o": 0}

    def __call__(self, indata, outdata, frames, time_info, status):
        started = time.perf_counter()
        if status:
            if status.input_overflow or status.input_underflow:
                self.xruns["i"] += 1
            if status.output_overflow or status.output_underflow:
                self.xruns["o"] += 1
        # copyto from a strided float32 column into a preallocated float64
        # buffer (astype(..., copy=False) still copies on a dtype change).
        # Compare with the buffer length, not blocksize: the buffers may have
        # grown after an oversize block (#71).
        if frames == self.mic.shape[0]:
            np.copyto(self.mic, indata[:, self.mic_i])
            mic = self.mic
            ref = None
            if self.ref_i is not None:
                np.copyto(self.ref, indata[:, self.ref_i])
                ref = self.ref
        else:
            n = frames
            if n > self.mic.shape[0]:
                # PortAudio delivered more frames than the stream blocksize
                # (variable-size host APIs). Grow once instead of raising in
                # the audio callback, which would abort the stream (#71).
                self.mic = np.empty(n, dtype=np.float64)
                self.ref = np.empty(n, dtype=np.float64)
            np.copyto(self.mic[:n], indata[:n, self.mic_i])
            mic = self.mic[:n]
            ref = None
            if self.ref_i is not None:
                np.copyto(self.ref[:n], indata[:n, self.ref_i])
                ref = self.ref[:n]
        y = self.engine.process(mic, ref)
        # In-place fill; only our output channel then gets the engine block.
        outdata[:frames] = 0
        n = frames if y.shape[0] == frames else min(y.shape[0], frames)
        outdata[:n, self.out_i] = y[:n]
        ring = self.times
        ring[self._t] = time.perf_counter() - started
        self._t += 1
        if self._t == ring.shape[0]:
            self._t = 0
        if self._tn < ring.shape[0]:
            self._tn += 1

    def last_times(self, k=None):
        """Most recent callback durations, oldest first, up to ``k`` samples."""
        n = self._tn
        if n == 0:
            return self.times[:0]
        if k is None or k > n:
            k = n
        if n < self.times.shape[0]:
            return self.times[:n][-k:].copy()
        start = (self._t - k) % self.times.shape[0]
        if start + k <= self.times.shape[0]:
            return self.times[start:start + k].copy()
        head = self.times.shape[0] - start
        out = np.empty(k, dtype=np.float64)
        out[:head] = self.times[start:]
        out[head:] = self.times[:k - head]
        return out


def apply_gc_freeze():
    """Collect, then freeze the GC so later allocations are not scanned.

    Issue #17: this showed no gain on the shared box; it is an optional
    laptop hint, not a required part of the callback path.
    """
    import gc
    gc.collect()
    gc.freeze()


def apply_thread_priority_hint():
    """Best-effort niceness bump. Returns True if the OS accepted it.

    Not required for correct audio. ``os.nice`` typically needs extra
    privileges (e.g. CAP_SYS_NICE); a refusal is ignored.
    """
    try:
        os.nice(-10)
        return True
    except (OSError, PermissionError, AttributeError):
        return False
