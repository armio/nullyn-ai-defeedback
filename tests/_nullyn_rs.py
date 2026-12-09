"""ctypes wrapper for the Rust port (``rust/nullyn-ffi``), used by the tests.

The library is found through ``NULLYN_RS_LIB`` or under
``rust/target/{release,debug}``; build it with
``cargo build --release -p nullyn-ffi`` in ``rust/``. ``load()`` returns None
when it is not built, so the tests can skip.

``RustEngine`` has the same ``process`` / ``reset`` / ``stats`` / ``block``
interface as :class:`nullyn.NullynEngine`, so ``nullyn.demo.run_loop`` can
drive either.
"""

from __future__ import annotations

import ctypes as C
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N_FEATURES = 17
NCAND = 5

_MODES = {"auto": 0, "notch": 1, "closedloop": 2}
_DETECTORS = {"nullyn_v0": 0, "v0": 0, "nullyn_v0.1": 1, "v0.1": 1, "nullyn_v0_1": 1,
              "classic": 2, "classic_notch": 2}


class NullynConfig(C.Structure):
    _fields_ = [
        ("fs", C.c_double),
        ("mode", C.c_int32),
        ("detector", C.c_int32),
        ("soundcheck_s", C.c_double),
        ("block_ms", C.c_double),
        ("tracking", C.c_int32),
        ("fallback", C.c_int32),
        ("probe_seed", C.c_uint64),
    ]


class NullynStats(C.Structure):
    _fields_ = [
        ("closed_loop", C.c_int32),
        ("has_afc", C.c_int32),
        ("notches_created", C.c_uint64),
        ("notches_active", C.c_uint64),
        ("depth_sum_db", C.c_double),
        ("gamma", C.c_double),
        ("use_fast", C.c_int32),
        ("tracking", C.c_int32),
        ("change_timer", C.c_uint64),
        ("n_path_changes", C.c_uint64),
        ("n_fast_blocks", C.c_uint64),
        ("n_blocks", C.c_uint64),
        ("frac_fast", C.c_double),
        ("nonfinite_samples", C.c_uint64),
    ]


def _lib_names():
    if sys.platform == "darwin":
        return ["libnullyn_ffi.dylib"]
    if sys.platform == "win32":
        return ["nullyn_ffi.dll"]
    return ["libnullyn_ffi.so"]


def find_library():
    env = os.environ.get("NULLYN_RS_LIB")
    if env:
        return Path(env) if Path(env).exists() else None
    for profile in ("release", "debug"):
        for name in _lib_names():
            p = ROOT / "rust" / "target" / profile / name
            if p.exists():
                return p
    return None


_LIB = None


def load():
    """The loaded library, or None if it has not been built."""
    global _LIB
    if _LIB is not None:
        return _LIB
    path = find_library()
    if path is None:
        return None
    lib = C.CDLL(str(path))
    dp = C.POINTER(C.c_double)
    lib.nullyn_config_default.restype = NullynConfig
    lib.nullyn_engine_new.argtypes = [C.POINTER(NullynConfig)]
    lib.nullyn_engine_new.restype = C.c_void_p
    lib.nullyn_engine_free.argtypes = [C.c_void_p]
    lib.nullyn_engine_free.restype = None
    lib.nullyn_engine_process.argtypes = [C.c_void_p, dp, dp, dp, C.c_size_t]
    lib.nullyn_engine_process.restype = C.c_int32
    lib.nullyn_engine_reset.argtypes = [C.c_void_p]
    lib.nullyn_engine_reset.restype = C.c_int32
    lib.nullyn_engine_block.argtypes = [C.c_void_p]
    lib.nullyn_engine_block.restype = C.c_size_t
    lib.nullyn_engine_stats.argtypes = [C.c_void_p, C.POINTER(NullynStats)]
    lib.nullyn_engine_stats.restype = C.c_int32
    lib.nullyn_engine_fifo_delay.argtypes = [C.c_void_p, C.c_size_t, C.c_int32]
    lib.nullyn_engine_fifo_delay.restype = C.c_size_t
    lib.nullyn_fifo_delay_samples.argtypes = [C.c_size_t, C.c_size_t]
    lib.nullyn_fifo_delay_samples.restype = C.c_int64
    lib.nullyn_peaking_eq.argtypes = [C.c_double, C.c_double, C.c_double, C.c_double, dp]
    lib.nullyn_peaking_eq.restype = C.c_int32
    lib.nullyn_sidechain_new.argtypes = [C.c_double]
    lib.nullyn_sidechain_new.restype = C.c_void_p
    lib.nullyn_sidechain_free.argtypes = [C.c_void_p]
    lib.nullyn_sidechain_free.restype = None
    lib.nullyn_sidechain_hop.argtypes = [C.c_void_p]
    lib.nullyn_sidechain_hop.restype = C.c_size_t
    lib.nullyn_sidechain_push.argtypes = [C.c_void_p, dp, C.c_size_t]
    lib.nullyn_sidechain_push.restype = C.c_int64
    lib.nullyn_sidechain_candidates.argtypes = [
        C.c_void_p, C.POINTER(C.c_int64), dp, dp, C.c_size_t]
    lib.nullyn_sidechain_candidates.restype = C.c_int64
    _LIB = lib
    return lib


def _ptr(a):
    return a.ctypes.data_as(C.POINTER(C.c_double))


def _f64(x):
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64).reshape(-1))


def peaking_eq(f0, gain_db, q, fs):
    """``(b, a)`` like :func:`nullyn.filters.peaking_eq`."""
    out = np.empty(6)
    assert load().nullyn_peaking_eq(f0, gain_db, q, fs, _ptr(out)) == 0
    return out[:3].copy(), out[3:].copy()


def fifo_delay_samples(n, block):
    d = load().nullyn_fifo_delay_samples(int(n), int(block))
    if d < 0:
        raise ValueError("n and block must be positive")
    return int(d)


class RustEngine:
    """The Rust engine behind the ``NullynEngine`` interface."""

    def __init__(self, fs=48000, mode="auto", detector="nullyn_v0", soundcheck_s=0.0,
                 block_ms=4.0, tracking=True, fallback=True, probe_seed=0):
        self._lib = load()
        if self._lib is None:
            raise RuntimeError("the Rust library is not built")
        cfg = self._lib.nullyn_config_default()
        cfg.fs = float(fs)
        cfg.mode = _MODES[mode]
        cfg.detector = _DETECTORS[str(detector).lower()]
        cfg.soundcheck_s = float(soundcheck_s)
        cfg.block_ms = float(block_ms)
        cfg.tracking = int(bool(tracking))
        cfg.fallback = int(bool(fallback))
        cfg.probe_seed = int(probe_seed)
        self._h = self._lib.nullyn_engine_new(C.byref(cfg))
        if not self._h:
            raise ValueError("invalid engine configuration")
        self.fs = float(fs)
        self.mode = mode
        self.block = int(self._lib.nullyn_engine_block(self._h))

    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            self._lib.nullyn_engine_free(h)
            self._h = None

    def reset(self):
        assert self._lib.nullyn_engine_reset(self._h) == 0

    def process(self, mic_block, ref_block=None):
        mic = _f64(mic_block)
        out = np.empty_like(mic)
        if ref_block is None:
            rp = None
        else:
            ref = _f64(ref_block)
            if len(ref) != len(mic):
                raise ValueError("ref_block length must match mic_block length")
            rp = _ptr(ref)
        rc = self._lib.nullyn_engine_process(self._h, _ptr(mic), rp, _ptr(out), len(mic))
        if rc != 0:
            raise RuntimeError(f"nullyn_engine_process failed ({rc})")
        return out

    def stats(self):
        s = NullynStats()
        assert self._lib.nullyn_engine_stats(self._h, C.byref(s)) == 0
        d = dict(notches_created=int(s.notches_created), notches_active=int(s.notches_active),
                 depth_sum_db=float(s.depth_sum_db))
        if s.has_afc:
            d.update(gamma=float(s.gamma), use_fast=bool(s.use_fast),
                     change_timer=int(s.change_timer), tracking=bool(s.tracking),
                     n_path_changes=int(s.n_path_changes), n_fast_blocks=int(s.n_fast_blocks),
                     n_blocks=int(s.n_blocks), frac_fast=float(s.frac_fast))
        d["mode"] = "closedloop" if s.closed_loop else "notch"
        d["nonfinite_samples"] = int(s.nonfinite_samples)
        return d

    def fifo_delay_samples(self, n, with_reference=True):
        return int(self._lib.nullyn_engine_fifo_delay(self._h, int(n), int(bool(with_reference))))


class RustSideChain:
    """The Rust side-chain analyser; ``push`` returns the frames like Python's."""

    def __init__(self, fs):
        self._lib = load()
        self._h = self._lib.nullyn_sidechain_new(float(fs))
        if not self._h:
            raise ValueError("invalid sample rate")
        self.hop = int(self._lib.nullyn_sidechain_hop(self._h))
        self._k = np.empty(NCAND, dtype=np.int64)
        self._f = np.empty(NCAND)
        self._x = np.empty((NCAND, N_FEATURES))

    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            self._lib.nullyn_sidechain_free(h)
            self._h = None

    def push(self, x):
        """Frames completed by ``x``, each a list of ``(k, f, features)``.

        Feeds ``x`` one hop at a time so every frame's candidates are read.
        """
        x = _f64(x)
        frames = []
        i = 0
        while i < len(x):
            chunk = x[i:i + self.hop]
            nf = self._lib.nullyn_sidechain_push(self._h, _ptr(chunk), len(chunk))
            assert nf >= 0
            if nf:
                n = self._lib.nullyn_sidechain_candidates(
                    self._h, self._k.ctypes.data_as(C.POINTER(C.c_int64)), _ptr(self._f),
                    _ptr(self._x), NCAND)
                frames.append([(int(self._k[j]), float(self._f[j]), self._x[j].copy())
                               for j in range(n)])
            i += len(chunk)
        return frames
