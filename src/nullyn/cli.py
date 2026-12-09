"""Command-line interface: offline WAV processing, real-time laptop I/O, demo."""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from . import __version__
from .engine import NullynEngine
from .rt import RtCallback, apply_gc_freeze, apply_thread_priority_hint


def _engine_from_args(args, fs):
    return NullynEngine(
        fs=fs,
        mode=getattr(args, "mode", "auto"),
        detector=getattr(args, "detector", "nullyn_v0"),
        soundcheck_s=getattr(args, "soundcheck", 0.0) or 0.0,
    )


def cmd_process(args):
    import soundfile as sf

    mic, fs = sf.read(args.mic, always_2d=True, dtype="float64")
    mic = mic[:, 0]
    ref = None
    if args.ref:
        r, fs_r = sf.read(args.ref, always_2d=True, dtype="float64")
        if fs_r != fs:
            raise SystemExit(f"reference sample rate {fs_r} does not match mic rate {fs}")
        ref = r[:, 0]
        n = min(len(mic), len(ref))
        mic, ref = mic[:n], ref[:n]
    engine = _engine_from_args(args, fs)
    # Process in engine-sized blocks so closed-loop stays aligned.
    B = engine.block
    out = np.zeros_like(mic)
    for i in range(0, len(mic), B):
        sl = slice(i, min(i + B, len(mic)))
        block = mic[sl]
        if len(block) < B:
            pad = B - len(block)
            mb = np.concatenate([block, np.zeros(pad)])
            rb = None if ref is None else np.concatenate([ref[sl], np.zeros(pad)])
            y = engine.process(mb, rb)[:len(block)]
        else:
            y = engine.process(block, None if ref is None else ref[sl])
        out[sl] = y
    sf.write(args.output, out, fs)
    stats = engine.stats()
    print(f"wrote {args.output}  ({len(out)} samples at {fs} Hz, mode={stats.get('mode')})")
    if "notches_created" in stats:
        print(f"  notches created: {stats['notches_created']}, "
              f"active: {stats['notches_active']}, "
              f"depth sum: {stats['depth_sum_db']:.1f} dB")
    return 0


def _require_sounddevice():
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise SystemExit(
            "sounddevice is required for real-time I/O. Install it with:\n"
            "  pip install 'nullyn[realtime]'"
        ) from exc
    return sd


def _device_table(sd):
    rows = []
    default = sd.default.device
    for i, d in enumerate(sd.query_devices()):
        mark = []
        if i == default[0]:
            mark.append("default in")
        if i == default[1]:
            mark.append("default out")
        rows.append({
            "id": i,
            "name": d["name"],
            "in": int(d["max_input_channels"]),
            "out": int(d["max_output_channels"]),
            "default_sr": d.get("default_samplerate"),
            "host": d.get("hostapi"),
            "mark": ", ".join(mark),
        })
    return rows


def cmd_list_devices(args=None):
    sd = _require_sounddevice()
    print("audio devices (PortAudio via sounddevice)")
    print(f"{'id':>4}  {'in':>3}  {'out':>3}  name")
    for r in _device_table(sd):
        extra = f"  [{r['mark']}]" if r["mark"] else ""
        print(f"{r['id']:4d}  {r['in']:3d}  {r['out']:3d}  {r['name']}{extra}")
    return 0


def _resolve_device(sd, spec, kind):
    if spec is None:
        return None
    # Allow a numeric index or a case-insensitive substring of the device name.
    try:
        return int(spec)
    except (TypeError, ValueError):
        pass
    name = str(spec).lower()
    hits = []
    for i, d in enumerate(sd.query_devices()):
        if kind == "input" and d["max_input_channels"] <= 0:
            continue
        if kind == "output" and d["max_output_channels"] <= 0:
            continue
        if name in d["name"].lower():
            hits.append(i)
    if not hits:
        raise SystemExit(f"no {kind} device matching {spec!r}. Use: nullyn rt --list-devices")
    if len(hits) > 1:
        listing = ", ".join(f"{i}: {sd.query_devices(i)['name']}" for i in hits)
        raise SystemExit(f"ambiguous {kind} device {spec!r}: {listing}")
    return hits[0]


# Notch-only callbacks have no FIFO, so a smaller block is pure win; 128 at
# 48 kHz (2.67 ms) matches the v0.2 default.
NOTCH_DEFAULT_BLOCKSIZE = 128


def resolve_blocksize(engine, requested, use_ref):
    """Pick the callback block and report the FIFO delay it implies.

    With a reference the default is the engine block (4 ms), which adds no
    FIFO delay. An explicit ``requested`` value is honoured as given.
    Returns ``(blocksize, fifo_delay_samples)``.
    """
    if requested is None:
        blocksize = engine.block if use_ref else NOTCH_DEFAULT_BLOCKSIZE
    else:
        blocksize = int(requested)
    if blocksize <= 0:
        raise SystemExit("--blocksize must be positive")
    return blocksize, engine.fifo_delay_samples(blocksize, with_reference=use_ref)


def parse_latency(value):
    """PortAudio latency: 'low', 'high', or seconds as a number."""
    if value is None:
        return "low"
    v = str(value).strip().lower()
    if v in ("low", "high"):
        return v
    try:
        x = float(v)
    except ValueError:
        raise SystemExit("--latency must be 'low', 'high' or a number of seconds") from None
    if x <= 0:
        raise SystemExit("--latency in seconds must be positive")
    return x


def validate_channels(mic_ch, ref_ch, out_ch):
    """Reject channel numbers below 1 (they are 1-based; issue #71)."""
    for flag, ch in (("--mic-channel", mic_ch), ("--ref-channel", ref_ch),
                     ("--output-channel", out_ch)):
        if ch is not None and int(ch) < 1:
            raise SystemExit(f"{flag} is 1-based and must be at least 1 (got {ch})")


def cmd_rt(args):
    sd = _require_sounddevice()
    if args.list_devices:
        return cmd_list_devices()
    validate_channels(args.mic_channel, args.ref_channel, args.output_channel)

    in_dev = _resolve_device(sd, args.input_device, "input")
    out_dev = _resolve_device(sd, args.output_device, "output")
    fs = int(args.samplerate)
    mic_ch = int(args.mic_channel)
    ref_ch = None if args.ref_channel is None else int(args.ref_channel)
    out_ch = int(args.output_channel)

    in_info = sd.query_devices(in_dev if in_dev is not None else sd.default.device[0])
    n_in_needed = max(mic_ch, ref_ch or 1)
    if in_info["max_input_channels"] < n_in_needed:
        raise SystemExit(
            f"input device {in_info['name']!r} has {in_info['max_input_channels']} "
            f"input channels; need at least {n_in_needed}"
        )
    out_info = sd.query_devices(out_dev if out_dev is not None else sd.default.device[1])
    if out_info["max_output_channels"] < out_ch:
        raise SystemExit(
            f"output device {out_info['name']!r} has {out_info['max_output_channels']} "
            f"output channels; need at least {out_ch}"
        )

    mode = args.mode
    if mode == "auto" and ref_ch is None:
        mode = "notch"
    if mode == "closedloop" and ref_ch is None:
        raise SystemExit("closed-loop mode needs --ref-channel pointing at the speaker-feed input")

    engine = NullynEngine(
        fs=fs,
        mode=mode,
        detector=args.detector,
        soundcheck_s=args.soundcheck or 0.0,
    )

    use_ref = mode in ("closedloop", "auto") and ref_ch is not None
    blocksize, fifo_delay = resolve_blocksize(engine, args.blocksize, use_ref)
    latency = parse_latency(args.latency)

    in_channels = n_in_needed
    out_channels = max(out_ch, 2 if out_info["max_output_channels"] >= 2 else 1)
    t0 = time.perf_counter()
    callback = RtCallback(engine, blocksize, mic_ch, ref_ch, out_ch)
    if getattr(args, "priority", False):
        ok = apply_thread_priority_hint()
        print("  thread-priority hint: "
              + ("applied (nice -10)" if ok else "not applied (OS refused)"))
    if getattr(args, "gc_freeze", False):
        # Warm the engine so the first real callback is not a first-time alloc,
        # then freeze the GC. Measured no gain on the shared box (issue #17).
        z = np.zeros(blocksize, dtype=np.float64)
        engine.process(z, z if use_ref else None)
        apply_gc_freeze()

    device = (in_dev, out_dev)
    stream = sd.Stream(
        samplerate=fs,
        blocksize=blocksize,
        device=device,
        channels=(in_channels, out_channels),
        dtype="float32",
        callback=callback,
        latency=latency,
    )
    buf_ms = 1000.0 * blocksize / fs
    print("Nullyn AI real-time (v1 laptop prototype)")
    print(f"  input device:  {in_info['name']}  (mic ch {mic_ch}"
          + (f", ref ch {ref_ch}" if ref_ch else ", no reference") + ")")
    print(f"  output device: {out_info['name']}  (out ch {out_ch})")
    print(f"  sample rate: {fs} Hz, callback block: {blocksize} samples ({buf_ms:.2f} ms)")
    print(f"  engine AFC/notch block: {engine.block} samples ({1000.0 * engine.block / fs:.2f} ms)")
    print(f"  requested PortAudio latency: {latency!r}")
    if fifo_delay:
        print(f"  WARNING: callback block {blocksize} is not a multiple of the engine block "
              f"{engine.block}; the engine FIFO adds {fifo_delay} samples "
              f"({1000.0 * fifo_delay / fs:.2f} ms). Use --blocksize {engine.block} (or a multiple).")
    else:
        print("  engine FIFO delay: 0 samples")
    print(f"  mode: {mode}, detector: {args.detector}")
    print("  Ctrl-C to stop.")
    with stream:
        # Sounddevice reports stream.latency as seconds (in, out) when available.
        try:
            lat = stream.latency
            if isinstance(lat, (tuple, list)) and len(lat) == 2:
                print(f"  PortAudio reported latency: in {lat[0]*1e3:.2f} ms, "
                      f"out {lat[1]*1e3:.2f} ms, "
                      f"round-trip (reported) {(lat[0]+lat[1])*1e3:.2f} ms")
            else:
                print(f"  PortAudio reported latency: {lat}")
        except Exception as exc:
            print(f"  PortAudio reported latency: unavailable ({exc})")
        print(f"  callback buffer latency (blocksize/fs): {buf_ms:.2f} ms  "
              "[this is not a measured analog-to-analog figure]")
        try:
            while True:
                time.sleep(1.0)
                arr = callback.last_times(200) * 1e3
                if arr.size:
                    print(
                        f"  callback CPU: median {np.median(arr):.3f} ms, "
                        f"p95 {np.percentile(arr, 95):.3f} ms, "
                        f"max {arr.max():.3f} ms  / {buf_ms:.2f} ms budget; "
                        f"xruns in/out {callback.xruns['i']}/{callback.xruns['o']}"
                    )
        except KeyboardInterrupt:
            print("\nstopped.")
    arr = callback.last_times() * 1e3
    if arr.size:
        print(
            f"measured callback processing time over {arr.size} blocks "
            f"(trailing window, cap {callback.times.size}), "
            f"{time.perf_counter()-t0:.1f} s: "
            f"median {np.median(arr):.3f} ms, mean {arr.mean():.3f} ms, "
            f"p95 {np.percentile(arr, 95):.3f} ms, max {arr.max():.3f} ms"
        )
        print("this is callback CPU time, not analog round-trip latency.")
    return 0


def cmd_demo(args):
    from .demo import run_demo
    result = run_demo(
        seconds=args.seconds,
        fs=args.samplerate,
        howl_hz=args.howl_hz,
        gain_db=args.gain_db,
        out_wav=args.output,
        mode=args.mode,
        detector=args.detector,
        quiet=args.quiet,
    )
    return 0 if result["ok"] else 1


def build_parser():
    p = argparse.ArgumentParser(
        prog="nullyn",
        description="Nullyn AI acoustic feedback suppression.",
    )
    p.add_argument("--version", action="version", version=f"nullyn {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp):
        sp.add_argument("--mode", choices=("auto", "notch", "closedloop"), default="auto",
                        help="auto uses the closed loop when a reference is provided")
        sp.add_argument("--detector", default="nullyn_v0",
                        choices=("nullyn_v0", "nullyn_v0.1", "classic"),
                        help="howl detector that steers the notch bank (default: nullyn_v0)")
        return sp

    sp = add_common(sub.add_parser("process", help="process a microphone WAV (optional speaker-ref WAV)"))
    sp.add_argument("mic", help="microphone (or channel-insert) WAV")
    sp.add_argument("-r", "--ref", help="speaker-feed reference WAV, same sample rate")
    sp.add_argument("-o", "--output", required=True, help="output WAV")
    sp.set_defaults(func=cmd_process)

    sp = add_common(sub.add_parser("rt", help="real-time v1 laptop prototype (USB interface in/out)"))
    sp.add_argument("--list-devices", action="store_true",
                    help="list input and output devices and exit")
    sp.add_argument("--input-device", help="input device index or name substring (default: system default)")
    sp.add_argument("--output-device", help="output device index or name substring (may differ from input)")
    sp.add_argument("--mic-channel", type=int, default=1, help="1-based input channel for the microphone")
    sp.add_argument("--ref-channel", type=int, default=None,
                    help="1-based input channel for the speaker-feed reference (enables closed loop)")
    sp.add_argument("--output-channel", type=int, default=1, help="1-based output channel")
    sp.add_argument("--blocksize", type=int, default=None,
                    help="callback block size in samples (default: the engine block, 192 at 48 kHz, "
                         "when a reference is used, so the engine adds no FIFO delay; 128 for notch only)")
    sp.add_argument("--latency", default="low",
                    help="PortAudio latency hint: low (default), high, or seconds")
    sp.add_argument("--samplerate", type=int, default=48000)
    sp.add_argument("--soundcheck", type=float, default=0.0,
                    help="seconds of closed-loop probe identification before passing audio")
    sp.add_argument("--gc-freeze", action="store_true",
                    help="freeze the Python GC after start-up (optional laptop hint; "
                         "no gain was measured on the shared development box)")
    sp.add_argument("--priority", action="store_true",
                    help="best-effort niceness bump (nice -10); ignored if the OS refuses. "
                         "Optional, not required for correct audio")
    sp.set_defaults(func=cmd_rt)

    # Alias so `nullyn --list-devices` is also easy to find via `nullyn rt --list-devices`.
    sp = sub.add_parser("list-devices", help="list audio input and output devices")
    sp.set_defaults(func=cmd_list_devices)

    sp = add_common(sub.add_parser("demo", help="simulate a feedback loop and show howl being suppressed"))
    sp.add_argument("--seconds", type=float, default=4.0)
    sp.add_argument("--samplerate", type=int, default=16000)
    sp.add_argument("--howl-hz", type=float, default=1250.0)
    sp.add_argument("--gain-db", type=float, default=6.0,
                    help="loop gain in dB relative to the delay-line stability limit")
    sp.add_argument("-o", "--output", help="optional WAV of the processed speaker signal")
    sp.add_argument("-q", "--quiet", action="store_true")
    sp.set_defaults(func=cmd_demo)

    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main() or 0)
