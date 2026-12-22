#!/usr/bin/env python3
"""Screen signal quality of every paired 2024 electron-ring shot: full X-ray traces, sampled Bdot windows."""

from __future__ import annotations

import argparse
import collections
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.signal import find_peaks, periodogram

from data_analysis.io.paths import output_path
from data_analysis.io.scope_reader import (
    read_trc_raw_and_header,
    read_trc_sampled_chunks,
    scale_trc_raw,
    trc_clip_mask,
)
from inventory_xray_bdot import (
    CSV_FIELDS,
    ShotRecord,
    build_inventory,
    check_data_roots,
    dates_tag,
    dipole_channel,
    round_or_blank,
    tagged_csv_name,
    write_csv,
)

LF_BAND_HZ = (1e6, 50e6)
WHISTLER_BAND_HZ = (150e6, 2000e6)
UWAVE_BAND_HZ = (2000e6, 2500e6)


def _median_and_sigma(sample: np.ndarray, vgain: float) -> tuple[float, float]:
    """Median and MAD-based sigma, floored at one ADC step."""
    med = float(np.median(sample))
    mad = float(np.median(np.abs(sample - med)))
    return med, max(1.4826 * mad, float(vgain))


def _estimate_baseline_and_noise(
    volts: np.ndarray,
    t0: float,
    dt: float,
    vgain: float,
) -> tuple[float, float]:
    """Estimate quiet baseline voltage and noise std for negative-going X-ray PMT traces."""
    n = len(volts)
    if t0 <= -2e-3:
        n_pre = min(n, max(100, int((-0.5e-3 - t0) / dt)))
        return _median_and_sigma(volts[:n_pre], vgain)

    # No pre-trigger (t0 ~ 0): X-ray pulses are negative-going, so quiet windows sit
    # near the upper end of block medians.
    block_len = max(64, int(round(1e-3 / dt)))
    n_blocks = n // block_len
    if n_blocks < 10:
        block_len = max(16, n // 20)
        n_blocks = n // block_len
    trimmed = volts[: n_blocks * block_len].reshape(n_blocks, block_len)
    blk_med = np.median(trimmed, axis=1)
    v_base = float(np.percentile(blk_med, 85))
    quiet_blk = trimmed[int(np.argmin(np.abs(blk_med - v_base)))]
    return v_base, _median_and_sigma(quiet_blk, vgain)[1]


def _pulse_metrics(seg: np.ndarray, dt: float, sigma: float) -> dict[str, Any]:
    """Peak, duty cycle, area and pulse count of a positive-going segment; zeros if under 5 samples.

    ``n_pulses`` is a screening count: 0.5 us max-pooled, scalar baseline, oversized
    pulses kept. It is not comparable with ``data_analysis.plasma.photons.Photons``.
    """
    if len(seg) < 5:
        return {"peak_V": 0.0, "duty_10sig": 0.0, "area_Vs": 0.0, "n_pulses": 0}

    bin_n = max(1, int(round(5e-7 / dt)))
    n_bins = len(seg) // bin_n
    n_pulses = 0
    if n_bins >= 5:
        pooled = seg[: n_bins * bin_n].reshape(n_bins, bin_n).max(axis=1)
        min_sep = max(1, int(round(1e-6 / (bin_n * dt))))
        n_pulses = len(find_peaks(pooled, height=max(8.0 * sigma, 0.01), distance=min_sep)[0])

    return {
        "peak_V": float(np.max(seg)),
        "duty_10sig": float(np.mean(seg > max(10.0 * sigma, 0.01))),
        "area_Vs": float(np.sum(np.maximum(seg, 0.0), dtype=np.float64) * dt),
        "n_pulses": n_pulses,
    }


def _emission_times_ms(s: np.ndarray, dt: float, t0: float, i0: int) -> tuple[float, float, float]:
    """``(t_peak, t10, t90)`` of ``s[i0:]`` in scope time; t10/t90 bound 10-90% of the positive area.

    t10/t90 have 0.05 ms resolution and are NaN when there is no positive area.
    """
    seg = s[i0:]
    t_peak = (t0 + (i0 + int(np.argmax(seg))) * dt) * 1e3

    blk = max(1, int(round(5e-5 / dt)))
    nb = len(seg) // blk
    if nb < 2:
        return t_peak, float("nan"), float("nan")
    cdf = np.cumsum(np.maximum(seg[: nb * blk], 0.0).reshape(nb, blk).sum(axis=1, dtype=np.float64))
    if cdf[-1] <= 0:
        return t_peak, float("nan"), float("nan")
    t10, t90 = (
        (t0 + (i0 + int(np.searchsorted(cdf, frac * cdf[-1])) * blk) * dt) * 1e3 for frac in (0.1, 0.9)
    )
    return t_peak, t10, t90


def analyze_xray_shot(
    x_rec: ShotRecord,
    xray_ch: str,
    b_rec: ShotRecord,
) -> dict[str, Any]:
    """Read and evaluate one X-ray shot waveform and its Bdot-window overlap."""
    raw, hdr = read_trc_raw_and_header(x_rec.channels[xray_ch])
    dt = hdr.dt
    t0 = hdr.t0
    n = len(raw)

    clip_idx = np.flatnonzero(trc_clip_mask(raw, hdr))
    clip_cnt = len(clip_idx)
    clip_pulses = 0
    if clip_cnt:
        clip_pulses = 1 + int(np.sum(np.diff(clip_idx) > max(10, int(round(1e-6 / dt)))))

    volts = scale_trc_raw(raw, hdr, dtype=np.float32)
    v_base, sigma = _estimate_baseline_and_noise(volts, t0, dt, hdr.hdr.vertical_gain)
    # Invert negative-going PMT signal -> positive pulse array
    s = v_base - volts

    # Active window: t >= 0 if pre-trigger exists, else full trace
    act_i0 = int(round(-t0 / dt)) if t0 < -1e-4 else 0
    if act_i0 >= n - 10:
        act_i0 = 0
    full_m = _pulse_metrics(s[act_i0:], dt, sigma)
    p50, p95 = (float(p) for p in np.percentile(s[act_i0:], [50.0, 95.0]))
    t_peak_ms, t10_ms, t90_ms = _emission_times_ms(s, dt, t0, act_i0)

    # Bdot overlap window; empty (all metrics zero) when the records do not overlap
    ov_i0 = max(0, min(n, int(round((b_rec.t0 - t0) / dt))))
    ov_i1 = max(ov_i0, min(n, int(round((b_rec.t1 - t0) / dt))))
    ov_m = _pulse_metrics(s[ov_i0:ov_i1], dt, sigma)
    area_frac = ov_m["area_Vs"] / full_m["area_Vs"] if full_m["area_Vs"] > 0 else 0.0

    # Widespread clipping (>5 distinct clipped events or >=0.1% of trace) vs minor
    # isolated cosmic/spark spikes (1-5 pulses hitting the 100 mV/div rail).
    if clip_pulses > 5 or clip_cnt / n >= 1e-3:
        x_status = "CLIPPED_ADC"
    elif full_m["peak_V"] > 4.0 or p50 > max(10.0 * sigma, 0.05) or full_m["duty_10sig"] > 0.20:
        x_status = "SATURATED_PILEUP"
    elif full_m["duty_10sig"] > 0.05:
        x_status = "MODERATE_PILEUP"
    elif full_m["n_pulses"] >= 10:
        x_status = "GOOD_PULSES" if clip_pulses == 0 else "GOOD_PULSES_MINOR_CLIP"
    else:
        x_status = "WEAK_OR_BG"

    in_bdot = (
        ov_m["n_pulses"] >= 5
        or ov_m["duty_10sig"] > 0.005
        or ov_m["peak_V"] > max(10.0 * sigma, 0.02)
    )

    dip_ch = dipole_channel(x_rec, xray_ch)
    dip_vpp = None
    dip_rms = None
    if dip_ch is not None:
        d_chunks, _, _ = read_trc_sampled_chunks(
            x_rec.channels[dip_ch], n_chunks=8, chunk_samples=16384, dtype=np.float32
        )
        if d_chunks:
            cat = np.concatenate(d_chunks)
            dip_vpp = float(np.max(cat) - np.min(cat))
            dip_rms = float(np.std(cat))

    return {
        "xray_vbase_V": round(v_base, 5),
        "xray_noise_std_V": round(sigma, 6),
        "xray_clip_cnt": clip_cnt,
        "xray_clip_pulses": clip_pulses,
        "xray_peak_V": round(full_m["peak_V"], 4),
        "xray_peak_snr": round(full_m["peak_V"] / sigma, 1),
        "xray_p50_V": round(p50, 5),
        "xray_p95_V": round(p95, 5),
        "xray_duty_10sig": round(full_m["duty_10sig"], 5),
        "xray_area_Vs": round(full_m["area_Vs"], 6),
        "xray_n_pulses": full_m["n_pulses"],
        "xray_t_peak_ms": round(t_peak_ms, 3),
        "xray_t10_ms": round_or_blank(t10_ms, 3),
        "xray_t90_ms": round_or_blank(t90_ms, 3),
        "xray_bdot_win_peak_V": round(ov_m["peak_V"], 4),
        "xray_bdot_win_pulses": ov_m["n_pulses"],
        "xray_bdot_win_duty": round(ov_m["duty_10sig"], 5),
        "xray_area_frac_in_bdot": round(area_frac, 4),
        "xray_in_bdot_win": in_bdot,
        "xray_status": x_status,
        "dipole_ch": dip_ch or "",
        "dipole_vpp_V": round_or_blank(dip_vpp, 4),
        "dipole_rms_V": round_or_blank(dip_rms, 5),
    }


def _band_rms(freqs: np.ndarray, power: np.ndarray, band_hz: tuple[float, float]) -> float:
    """RMS in a band from one-sided power per bin (V^2); NaN if the sampling rate barely reaches the band."""
    f_lo, f_hi = band_hz
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    if freqs[-1] < f_lo * 1.1 or not np.any(mask):
        return float("nan")
    return float(np.sqrt(np.sum(power[mask])))


def analyze_bdot_shot(b_rec: ShotRecord) -> dict[str, Any]:
    """Screen Bdot channels via seek-sampled chunks for clipping, dead channels, and band RMS."""
    ch_stats: dict[str, dict[str, Any]] = {}
    fs_hz = 0.0

    for ch in sorted(b_rec.channels):
        chunks, hdr, n_clipped = read_trc_sampled_chunks(
            b_rec.channels[ch], n_chunks=16, chunk_samples=32768, dtype=np.float32
        )
        if not chunks:
            continue
        fs_hz = 1.0 / hdr.dt
        n_pts = len(chunks[0])
        full_chunks = np.stack([c for c in chunks if len(c) == n_pts]).astype(np.float64)
        freqs, psd = periodogram(full_chunks, fs=fs_hz, window=np.hanning(n_pts), detrend="constant")
        # V^2/Hz -> mean V^2 per bin across full-length chunks (do not dilute by a short trailing chunk).
        power = psd.mean(axis=0) * (fs_hz / n_pts)

        v_rms = float(
            np.sqrt(
                np.average(
                    [np.var(c, dtype=np.float64) for c in chunks],
                    weights=[len(c) for c in chunks],
                )
            )
        )
        if n_clipped > 10:
            c_state = "CLIPPED"
        elif v_rms < 1e-3:
            c_state = "DEAD"
        else:
            c_state = "OK"

        ch_stats[ch] = {
            "v_rms": v_rms,
            "clip": n_clipped,
            "rms_lf": _band_rms(freqs, power, LF_BAND_HZ),
            "rms_wh": _band_rms(freqs, power, WHISTLER_BAND_HZ) if fs_hz >= 400e6 else float("nan"),
            "rms_uw": _band_rms(freqs, power, UWAVE_BAND_HZ) if fs_hz >= 4.5e9 else float("nan"),
            "state": c_state,
        }

    def max_finite(key: str) -> float:
        return max((st[key] for st in ch_stats.values() if not np.isnan(st[key])), default=float("nan"))

    dead_chs = [c for c, st in ch_stats.items() if st["state"] == "DEAD"]
    clip_chs = [c for c, st in ch_stats.items() if st["state"] == "CLIPPED"]
    max_wh = max_finite("rms_wh")
    max_uw = max_finite("rms_uw")

    if dead_chs and len(dead_chs) == len(ch_stats):
        b_status = "ALL_DEAD"
    elif dead_chs:
        b_status = f"PARTIAL_DEAD({','.join(dead_chs)})"
    elif clip_chs:
        b_status = f"CLIPPED({','.join(clip_chs)})"
    elif fs_hz < 400e6:
        b_status = "LF_SAMPLING_ONLY"
    elif max_wh >= 0.02:
        b_status = "WHISTLER_ACTIVE"
    elif max_uw >= 0.05:
        b_status = "UWAVE_PICKUP_ONLY"
    else:
        b_status = "LOW_SIGNAL_OR_QUIET"

    return {
        "bdot_status": b_status,
        "bdot_dead_chs": ",".join(dead_chs),
        "bdot_clip_cnt": sum(st["clip"] for st in ch_stats.values()),
        "bdot_max_rms_V": round(max((st["v_rms"] for st in ch_stats.values()), default=0.0), 5),
        "bdot_max_lf_rms_V": round_or_blank(max_finite("rms_lf"), 5),
        "bdot_max_whistler_rms_V": round_or_blank(max_wh, 5),
        "bdot_max_uwave_rms_V": round_or_blank(max_uw, 5),
        "bdot_ch_rms_detail": "; ".join(
            f"{c}:{st['v_rms']:.3f}V({st['state']})" for c, st in ch_stats.items()
        ),
    }


READ_ERROR = "READ_ERROR"

QUALITY_FIELDS = [f for f in CSV_FIELDS if f not in ("xray_chs_all", "notion_notes")] + [
    "xray_status", "xray_in_bdot_win", "xray_vbase_V", "xray_noise_std_V",
    "xray_clip_cnt", "xray_clip_pulses", "xray_peak_V", "xray_peak_snr", "xray_p50_V", "xray_p95_V",
    "xray_duty_10sig", "xray_area_Vs", "xray_n_pulses",
    "xray_t_peak_ms", "xray_t10_ms", "xray_t90_ms",
    "xray_bdot_win_peak_V", "xray_bdot_win_pulses", "xray_bdot_win_duty", "xray_area_frac_in_bdot",
    "dipole_ch", "dipole_vpp_V", "dipole_rms_V",
    "bdot_status", "bdot_dead_chs", "bdot_clip_cnt",
    "bdot_max_rms_V", "bdot_max_lf_rms_V", "bdot_max_whistler_rms_V", "bdot_max_uwave_rms_V",
    "bdot_ch_rms_detail",
    "read_error",
    "notion_notes",
]


def _audit_or_error(status_key: str, analyze: Callable[..., dict[str, Any]], *args: Any) -> tuple[dict[str, Any], str]:
    """``(metrics, error)``; a failed shot has only ``status_key`` set, to READ_ERROR."""
    # Broad catch: one bad trace must not lose an hour-long run. The message goes to read_error.
    try:
        return analyze(*args), ""
    except Exception as exc:
        check_data_roots()  # a drive lost mid-run must stop the audit, not fill the CSV with errors
        return {status_key: READ_ERROR}, f"{status_key.removesuffix('_status')}:{exc}"


def run_quality_check(
    dates_filter: set[str] | None = None,
    skip_bdot: bool = False,
    include_fn_mismatch: bool = True,
) -> list[dict[str, Any]]:
    inv = build_inventory(dates_filter=dates_filter)
    valid_statuses = {"VERIFIED_BOTH", "MATCHED_BY_TIMESTAMP"}
    if include_fn_mismatch:
        valid_statuses.add("FILENAME_ONLY_TIME_MISMATCH")

    targets = [r for r in inv["rows"] if r["pairing_status"] in valid_statuses]
    print(f"Auditing {len(targets)} paired X-ray + Bdot shots (skip_bdot={skip_bdot})...")

    t_start = time.perf_counter()
    checked_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(targets, 1):
        x_metrics, x_error = _audit_or_error(
            "xray_status", analyze_xray_shot, row["_xray_rec"], row["xray_ch"], row["_bdot_rec"]
        )
        if skip_bdot:
            b_metrics, b_error = {"bdot_status": "SKIPPED"}, ""
        else:
            b_metrics, b_error = _audit_or_error("bdot_status", analyze_bdot_shot, row["_bdot_rec"])
        read_error = "; ".join(e for e in (x_error, b_error) if e)
        checked_rows.append({**row, **x_metrics, **b_metrics, "read_error": read_error})

        if idx % 50 == 0 or idx == len(targets):
            elapsed = time.perf_counter() - t_start
            print(f"  [{idx:3d}/{len(targets)}] elapsed={elapsed:.1f}s")

    failed = [r for r in checked_rows if r["read_error"]]
    if failed:
        print(f"WARNING: {len(failed)}/{len(checked_rows)} shots had unreadable traces (see read_error):")
        for r in failed:
            print(f"  [{r['date']}] X-ray #{r['xray_shot']} / Bdot #{r['bdot_shot']}: {r['read_error']}")
    if checked_rows and all(r["xray_status"] == READ_ERROR for r in checked_rows):
        raise RuntimeError(f"All {len(checked_rows)} X-ray traces failed; first error: {failed[0]['read_error']}")
    return checked_rows


def _median_volts(items: list[dict[str, Any]], key: str) -> str:
    vals = [i[key] for i in items if i.get(key, "") != ""]
    return f"{np.median(vals):.4f}V" if vals else "n/a"


def _band_label(name: str, band_hz: tuple[float, float]) -> str:
    return f"{name}({band_hz[0] / 1e9:g}-{band_hz[1] / 1e9:g}GHz)"


def print_quality_summary(rows: list[dict[str, Any]]) -> None:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        groups[(r["date"], r["group"], r["pairing_status"])].append(r)

    print("\n=== Grouped Quality Summary ===")
    for (d, grp, pstat), items in sorted(groups.items()):
        first = items[0]
        x_cnt = collections.Counter(i["xray_status"] for i in items)
        b_cnt = collections.Counter(i["bdot_status"] for i in items)
        x_ok = [i for i in items if i["xray_status"] != READ_ERROR]
        in_win = sum(i["xray_in_bdot_win"] for i in x_ok)
        med_peak, med_pulses, med_duty = (
            np.median([i[k] for i in x_ok]) if x_ok else float("nan")
            for k in ("xray_peak_V", "xray_n_pulses", "xray_duty_10sig")
        )
        x_win = f"[{first['xray_t0_ms']}, {first['xray_t1_ms']}]"
        b_win = f"[{first['bdot_t0_ms']}, {first['bdot_t1_ms']}]"

        print(f"\n[{d}] {grp} ({pstat}, n={len(items)})")
        print(f"  B={first['b_field']} | uw={first['uwave']} | X_win={x_win}ms B_win={b_win}ms ov={first['overlap_ms']}ms | ch={first['xray_ch']} / {first['bdot_chs']}")
        print(f"  X-ray: {dict(x_cnt)} | in_Bdot_win={in_win}/{len(x_ok)} | med_peak={med_peak:.3f}V med_pulses={med_pulses:.0f} med_duty={med_duty:.4f}")
        print(
            f"  Bdot : {dict(b_cnt)} | med_rms={_median_volts(items, 'bdot_max_rms_V')} "
            f"{_band_label('whistler', WHISTLER_BAND_HZ)}={_median_volts(items, 'bdot_max_whistler_rms_V')} "
            f"{_band_label('uwave', UWAVE_BAND_HZ)}={_median_volts(items, 'bdot_max_uwave_rms_V')}"
        )
        if first["notion_notes"]:
            print(f"  Note : {first['notion_notes']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit X-ray and Bdot data quality for paired 2024 shots.")
    parser.add_argument("--dates", nargs="*", default=None, help="Optional YYYYMMDD dates to filter")
    parser.add_argument("--skip-bdot", action="store_true", help="Skip chunked Bdot screening")
    parser.add_argument(
        "--exclude-fn-mismatch",
        action="store_true",
        help="Exclude FILENAME_ONLY_TIME_MISMATCH pairs from the audit",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output CSV path (default: xray_bdot_quality_check.csv, with any filters added to the name)",
    )
    args = parser.parse_args()
    out_csv = args.out or str(output_path("2024-eRing", tagged_csv_name(
        "xray_bdot_quality_check",
        dates_tag(args.dates),
        "skip-bdot" if args.skip_bdot else "",
        "no-fn-mismatch" if args.exclude_fn_mismatch else "",
    )))

    rows = run_quality_check(
        dates_filter=set(args.dates) if args.dates else None,
        skip_bdot=args.skip_bdot,
        include_fn_mismatch=not args.exclude_fn_mismatch,
    )
    write_csv(rows, QUALITY_FIELDS, out_csv)
    print_quality_summary(rows)
    print(f"\nSaved quality check CSV to: {out_csv}")


if __name__ == "__main__":
    main()
