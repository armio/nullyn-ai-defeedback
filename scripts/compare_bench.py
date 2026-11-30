#!/usr/bin/env python3
"""Compare two ``bench_latency.py --json`` results and flag median regressions.

Used by CI (issue #23). CI runners are shared and noisy, so the threshold is
generous: a configuration fails only if its median per-block time is more than
``--threshold`` (default 25%) above the baseline **and** at least
``--min-delta-ms`` (default 0.010 ms) slower in absolute terms. The absolute
floor keeps very cheap configurations (notch-only is ~0.02 ms per block) from
failing on timer noise. p95/p99 are reported but never fail the check.

    python scripts/compare_bench.py base.json head.json [--summary out.md]

Exit code 1 on a regression, 0 otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys


def _key(r):
    return (int(r["fs"]), r["mode"], r.get("detector", ""))


def compare(base, head, threshold=0.25, min_delta_ms=0.010):
    """Return (rows, failed). Each row is a dict for one configuration."""
    b = {_key(r): r for r in base["results"]}
    rows, failed = [], False
    for r in head["results"]:
        k = _key(r)
        if k not in b:
            rows.append(dict(key=k, status="new", head=r, base=None))
            continue
        o = b[k]
        ratio = r["median_ms"] / o["median_ms"] if o["median_ms"] > 0 else float("inf")
        delta = r["median_ms"] - o["median_ms"]
        bad = ratio > 1.0 + threshold and delta >= min_delta_ms
        failed |= bad
        rows.append(dict(key=k, status="REGRESSION" if bad else "ok", head=r, base=o,
                         ratio=ratio, delta=delta))
    return rows, failed


def render(rows, threshold, min_delta_ms, base_label, head_label):
    out = [f"### Latency benchmark: `{head_label}` vs `{base_label}`", "",
           f"Fails if the median is > {threshold:.0%} slower **and** ≥ {min_delta_ms:.3f} ms slower. "
           "p95/p99 are informational (CI runners are noisy).", "",
           "| config | median base → head (ms) | ratio | p95 base → head | p99 base → head | status |",
           "|---|---|---|---|---|---|"]
    for row in rows:
        fs, mode, det = row["key"]
        h = row["head"]
        cfg = f"{fs} {mode} {det}".strip()
        if row["base"] is None:
            out.append(f"| {cfg} | — → {h['median_ms']:.3f} | — | — → {h['p95_ms']:.3f} | — → {h['p99_ms']:.3f} | new |")
            continue
        o = row["base"]
        out.append(f"| {cfg} | {o['median_ms']:.3f} → {h['median_ms']:.3f} | {row['ratio']:.2f}× | "
                   f"{o['p95_ms']:.3f} → {h['p95_ms']:.3f} | {o['p99_ms']:.3f} → {h['p99_ms']:.3f} | {row['status']} |")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base")
    ap.add_argument("head")
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--min-delta-ms", type=float, default=0.010)
    ap.add_argument("--summary", help="append a Markdown table here (e.g. $GITHUB_STEP_SUMMARY)")
    a = ap.parse_args(argv)
    with open(a.base) as f:
        base = json.load(f)
    with open(a.head) as f:
        head = json.load(f)
    rows, failed = compare(base, head, a.threshold, a.min_delta_ms)
    text = render(rows, a.threshold, a.min_delta_ms,
                  base.get("meta", {}).get("label", "base"), head.get("meta", {}).get("label", "head"))
    print(text)
    if a.summary:
        with open(a.summary, "a") as f:
            f.write(text)
    if failed:
        print("Median latency regression above the threshold.", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
