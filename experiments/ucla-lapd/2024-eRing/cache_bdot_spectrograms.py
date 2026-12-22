#!/usr/bin/env python3
"""Cache contiguous dual-band spectrograms of every 2024 Bdot trace, with an index CSV of shot metadata."""

from __future__ import annotations

import argparse
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from data_analysis.io.paths import output_path
from data_analysis.io.scope_reader import read_trc_raw_and_header, scale_trc_raw, trc_clip_mask
from data_analysis.signal import DualBandSpectrogram, dual_band_spectrogram
from inventory_xray_bdot import build_inventory

SUBSET_DATES = {
    "octnov": {"20241028", "20241029", "20241030", "20241031", "20241101", "20241102"},
    "dec": {"20241217", "20241218"},
}
# Dec 19 is excluded: its Bdot traces are 100 MS/s, far below the HF band.
SUBSET_DATES["all"] = SUBSET_DATES["octnov"] | SUBSET_DATES["dec"]

DEFAULT_CHANNELS = {"octnov": ["C1", "C2", "C3"], "dec": ["C2", "C3"], "all": ["C1", "C2", "C3"]}
DEFAULT_N_TIME_BINS = 100

SHOT_KEY = ["bdot_dir", "bdot_prefix", "bdot_shot"]
XRAY_COUNT_COLS = ["xray_n_pulses", "xray_bdot_win_pulses"]  # -1 = shot not in the quality check, or unreadable there
XRAY_QC_COLS = [
    "xray_status", *XRAY_COUNT_COLS,
    "xray_t_peak_ms", "xray_t10_ms", "xray_t90_ms", "xray_area_Vs", "xray_area_frac_in_bdot",
]

N_WORKERS = 3  # each holds one trace's int16 and float32 arrays (~0.6 GB at 100 M samples)
_READ_LOCK = threading.Lock()  # one sequential read at a time from the external drive


def discover_bdot_shots(dates: set[str], qc_csv: str) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """``(index, channel_paths)``, one entry per Bdot shot in the inventory; X-ray metrics come from ``qc_csv``."""
    rows = [r for r in build_inventory(dates)["rows"] if r["_bdot_rec"] is not None]
    if not rows:
        raise RuntimeError(f"No Bdot shots found for dates {sorted(dates)}")
    rows.sort(key=lambda r: (r["date"], r["bdot_dir"], r["bdot_prefix"], int(r["bdot_shot"])))
    df = pd.DataFrame([
        {
            "date": int(r["date"]),
            "group": r["group"],
            "b_field": r["b_field"],
            "uwave": r["uwave"],
            "condition": r["condition"],
            "pairing_status": r["pairing_status"],
            "bdot_dir": r["bdot_dir"],
            "bdot_prefix": r["bdot_prefix"],
            "bdot_shot": int(r["bdot_shot"]),
            "avail_chs": r["bdot_chs"],
            "bdot_t0_ms": r["bdot_t0_ms"],
            "bdot_fs_GHz": r["bdot_fs_GHz"],
            "bdot_n_samples": r["_bdot_rec"].n_samples,
            "xray_shot": int(r.get("xray_shot", -1)),
        }
        for r in rows
    ])
    if os.path.exists(qc_csv):
        qc = pd.read_csv(qc_csv)[SHOT_KEY + XRAY_QC_COLS]
        df = df.merge(qc, on=SHOT_KEY, how="left", validate="one_to_one")
        paired = df["pairing_status"] != "BDOT_ONLY"
        n_blank = int((paired & df["xray_n_pulses"].isna()).sum())
        if n_blank:
            print(
                f"WARNING: {n_blank} of {int(paired.sum())} paired shots have no X-ray metrics in {qc_csv} "
                "(not audited, or unreadable there); their X-ray columns will be blank"
            )
    else:
        print(f"WARNING: {qc_csv} not found; X-ray metrics will be blank")
        df = df.reindex(columns=[*df.columns, *XRAY_QC_COLS])
    df[XRAY_COUNT_COLS] = df[XRAY_COUNT_COLS].fillna(-1).astype(int)
    return df, [r["_bdot_rec"].channels for r in rows]


def _trace_spectrogram(path: str, n_time_bins: int) -> tuple[DualBandSpectrogram | None, int, str]:
    """``(spectrogram, clipped samples, error)``; on failure ``(None, -2, message)``."""
    # Broad catch: one bad trace must not lose an hour-long run. The message goes to read_error.
    try:
        with _READ_LOCK:
            raw, hdr = read_trc_raw_and_header(path)
        volts = scale_trc_raw(raw, hdr, dtype=np.float32)
        spec = dual_band_spectrogram(volts, dt=float(hdr.dt), t0=float(hdr.t0), n_time_bins=n_time_bins)
        return spec, int(np.count_nonzero(trc_clip_mask(raw, hdr))), ""
    except Exception as exc:
        return None, -2, str(exc)


def _cache_stem(subset: str, dates: set[str], channels: list[str], n_time_bins: int) -> str:
    """Cache filename stem: the subset, plus the dates, channels and time bins that differ from its defaults."""
    parts = [subset]
    if dates != SUBSET_DATES[subset]:
        parts += sorted(dates)
    if set(channels) != set(DEFAULT_CHANNELS[subset]):
        parts.append("-".join(sorted(channels)))
    if n_time_bins != DEFAULT_N_TIME_BINS:
        parts.append(f"{n_time_bins}bins")
    return "_".join(parts)


def build_cache(
    subset: str,
    channels: list[str],
    n_time_bins: int,
    out_dir: str,
    dates: set[str],
    qc_csv: str,
) -> None:
    t_start = time.time()
    stem = _cache_stem(subset, dates, channels, n_time_bins)
    df, channel_paths = discover_bdot_shots(dates, qc_csv)
    jobs = [
        (i, ci, paths[ch])
        for i, paths in enumerate(channel_paths)
        for ci, ch in enumerate(channels)
        if ch in paths
    ]
    if not jobs:
        raise RuntimeError(f"No Bdot traces on channels {channels}")

    n_shots = len(df)
    specs: dict[tuple[int, int], DualBandSpectrogram] = {}
    clips = np.full((n_shots, len(channels)), -1)  # -1 = channel not recorded
    errors: list[list[str]] = [[] for _ in range(n_shots)]
    with ThreadPoolExecutor(N_WORKERS) as pool:
        results = pool.map(lambda job: _trace_spectrogram(job[2], n_time_bins), jobs)
        for n_done, ((i, ci, _), (spec, n_clipped, error)) in enumerate(zip(jobs, results), 1):
            clips[i, ci] = n_clipped
            if spec is None:
                errors[i].append(f"{channels[ci]}:{error}")
            else:
                specs[i, ci] = spec
            if n_done % 50 == 0 or n_done == len(jobs):
                print(
                    f"[{stem}] {n_done}/{len(jobs)} traces "
                    f"({time.time() - t_start:.1f}s, errors={n_done - len(specs)})",
                    flush=True,
                )
    if not specs:
        raise RuntimeError(f"All {len(jobs)} traces failed; first error: {next(e for e in errors if e)}")

    first = next(iter(specs.values()))

    def stack(field: str) -> np.ndarray:
        """``(n_shots, n_channels, ...)``; NaN for a missing or failed channel."""
        template = getattr(first, field)
        out = np.full((n_shots, len(channels), *template.shape), np.nan, dtype=template.dtype)
        for key, spec in specs.items():
            out[key] = getattr(spec, field)
        return out

    t_bins_ms = np.full((n_shots, n_time_bins), np.nan)
    for (i, _), spec in specs.items():
        if np.isnan(t_bins_ms[i, 0]):  # channels share one trigger; the first one read sets the axis
            t_bins_ms[i] = spec.t_bins_s * 1e3

    df["shot_idx"] = np.arange(n_shots)
    for ci, ch in enumerate(channels):
        df[f"{ch}_clip"] = clips[:, ci]
    df["read_error"] = [";".join(e) for e in errors]

    os.makedirs(out_dir, exist_ok=True)
    npz_path = os.path.join(out_dir, f"bdot_spectrograms_{stem}.npz")
    idx_path = os.path.join(out_dir, f"bdot_spectrograms_{stem}_index.csv")
    df.to_csv(idx_path, index=False)
    np.savez_compressed(
        npz_path,
        hf_db=stack("hf_db"),
        lf_db=stack("lf_db"),
        rms_v=stack("rms_v"),
        absmax_v=stack("absmax_v"),
        t_bins_ms=t_bins_ms,
        hf_freqs_mhz=first.hf_freqs_hz * 1e-6,
        lf_freqs_mhz=first.lf_freqs_hz * 1e-6,
        channel_names=np.array(channels),
    )
    print(f"[{stem}] Saved {npz_path} and {idx_path} in {time.time() - t_start:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache contiguous dual-band spectrograms for 2024 Bdot shots.")
    parser.add_argument("--subset", choices=list(SUBSET_DATES), default="octnov")
    parser.add_argument("--channels", nargs="+", default=None, help="Channels to scan (default: C2 C3 for dec, else C1 C2 C3)")
    parser.add_argument(
        "--dates",
        nargs="*",
        default=None,
        help="YYYYMMDD dates to use instead of the subset's (non-default dates, channels and time bins are added to the output names)",
    )
    parser.add_argument("--n-time-bins", type=int, default=DEFAULT_N_TIME_BINS)
    parser.add_argument("--out-dir", default=str(output_path("2024-eRing")), help="Output directory")
    parser.add_argument(
        "--qc-csv",
        default=str(output_path("2024-eRing", "xray_bdot_quality_check.csv")),
        help="Output of check_xray_bdot_data.py",
    )
    args = parser.parse_args()

    build_cache(
        subset=args.subset,
        channels=args.channels or DEFAULT_CHANNELS[args.subset],
        n_time_bins=args.n_time_bins,
        out_dir=args.out_dir,
        dates=set(args.dates) if args.dates else SUBSET_DATES[args.subset],
        qc_csv=args.qc_csv,
    )


if __name__ == "__main__":
    main()
