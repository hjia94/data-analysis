#!/usr/bin/env python3
"""Per-probe blind spectrogram anomaly scores, WT/BG and X-ray statistics, and contact sheets."""

from __future__ import annotations

import argparse
import os
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import uniform_filter

from data_analysis.io.paths import output_path

HF_BAND_MHZ = (50.0, 2000.0)
# Not WHISTLER_BAND_HZ of check_xray_bdot_data.py (150-2000 MHz); the two are not comparable.
WHISTLER_BAND_MHZ = (150.0, 1600.0)
BROADBAND_MHZ = (350.0, 1600.0)
UWAVE_BAND_MHZ = (2000.0, 2500.0)
LF_BAND_MHZ = (0.4, 50.0)

MIN_SHOTS = 4  # fewest shots for a run template, a robust z-score, or a WT/BG comparison

METRIC_COLS = [
    "nb_excess_dB", "f_nb_MHz", "t_nb_ms", "morph_z", "pca2_dB", "quench_dB",
    "lf_coh_dB", "f_lf_MHz", "t_lf_ms", "quiet_burst_dB", "uw_dev_dB", "spatial_asym_dB",
]
# (z-score name, metric, sign that makes "anomalous" positive, MAD floor)
Z_MODES = [
    ("nb_ex", "nb_excess_dB", 1.0, 1.5),
    ("lf_coh", "lf_coh_dB", 1.0, 1.5),
    ("quench", "quench_dB", -1.0, 1.5),
    ("morph", "morph_z", 1.0, 0.25),
    ("pca2", "pca2_dB", 1.0, 1.5),
]
BDOT_STAT_COLS = ["ch_max_z", "nb_excess_dB", "lf_coh_dB", "quench_dB", "morph_z", "pca2_dB", "quiet_burst_dB"]
XRAY_STAT_COLS = ["xray_n_pulses", "xray_bdot_win_pulses", "xray_area_Vs", "xray_area_frac_in_bdot", "xray_t_peak_ms"]


def make_run_key(row: pd.Series) -> str:
    """Homogeneous run identifier merging paired WT/BG conditions at matching (t0, fs, B)."""
    d = int(row["date"])
    suffix = f"t0_{row['bdot_t0_ms']:.1f}__fs_{row['bdot_fs_GHz']:.1f}"
    if row["condition"] == "KAPTON":
        # One group spans several camera series, which only the filename prefix separates.
        bf = re.sub(r"\s+", "", str(row["b_field"]))
        return f"{d}__{row['bdot_prefix']}__{bf}__{suffix}"

    run = re.sub(r"_(wt|bg)$", "", row["group"])
    if "good_data" in row["bdot_dir"].lower():
        parent, run = os.path.split(row["bdot_dir"])
        if run.lower() == "background":
            run = os.path.basename(parent)
    return f"{d}__{run}__{suffix}"


def classify_probe_flag(row: pd.Series) -> str:
    """Run templates use only ``CLEAN`` shots, unless a run has fewer than MIN_SHOTS of them."""
    if row["date"] == 20241028 and row["bdot_shot"] == 0:
        return "MOVED_PROBE_X30"  # P20 was at x=30, not (0, 0)
    if "dist_HV_scan" in row["group"]:
        return "DIST_HV_SCAN_SKIP"
    if row["pairing_status"] in ("FILENAME_ONLY_TIME_MISMATCH", "BDOT_ONLY"):
        return "MISMATCH_OR_BDOT_ONLY"
    return "CLEAN"


def _in_band(freqs_mhz: np.ndarray, band_mhz: tuple[float, float]) -> np.ndarray:
    return (freqs_mhz >= band_mhz[0]) & (freqs_mhz <= band_mhz[1])


def _smooth3(a: np.ndarray) -> np.ndarray:
    return uniform_filter(a, size=3, mode="nearest")


def _peak(a: np.ndarray) -> tuple[int, int]:
    return np.unravel_index(int(np.argmax(a)), a.shape)


def score_channel_anomalies(
    df: pd.DataFrame,
    hf_ch: np.ndarray,
    lf_ch: np.ndarray,
    t_bins_ms: np.ndarray,
    hf_freqs_mhz: np.ndarray,
    lf_freqs_mhz: np.ndarray,
    channel_name: str,
    hf_asym_ref: np.ndarray | None = None,
) -> pd.DataFrame:
    """Score one fixed probe/channel against its run's median spectrogram and rank-2 SVD subspace.

    Spectrograms are ``(n_shots, n_time_bins, n_freqs)`` in dB, row-indexed by ``shot_idx``;
    a shot without data must be all NaN. ``df`` needs ``shot_idx``, ``run_key`` and
    ``probe_flag``. ``hf_asym_ref`` is another probe's HF array, for ``spatial_asym_dB``.
    """
    hf = np.asarray(hf_ch, dtype=np.float32)
    lf = np.asarray(lf_ch, dtype=np.float32)
    m_hf = _in_band(hf_freqs_mhz, HF_BAND_MHZ)
    m_uw = _in_band(hf_freqs_mhz, UWAVE_BAND_MHZ)
    m_lf = _in_band(lf_freqs_mhz, LF_BAND_MHZ)
    f_hf = hf_freqs_mhz[m_hf]
    f_lf = lf_freqs_mhz[m_lf]
    m_wh = _in_band(f_hf, WHISTLER_BAND_MHZ)
    m_bb = _in_band(f_hf, BROADBAND_MHZ)

    rows: list[dict[str, Any]] = []
    for _, grp in df.groupby("run_key", sort=False):
        idxs = grp["shot_idx"].to_numpy(dtype=int)
        s_hf = hf[idxs][:, :, m_hf]
        valid = ~np.isnan(s_hf).all(axis=(1, 2))
        tmpl = (grp["probe_flag"].to_numpy() == "CLEAN") & valid
        if tmpl.sum() < MIN_SHOTS:
            tmpl = valid
        n_tmpl = int(tmpl.sum())

        recs: list[dict[str, Any]] = [
            {"shot_idx": int(i), "channel": channel_name, "n_tmpl": n_tmpl, **dict.fromkeys(METRIC_COLS, np.nan)}
            for i in idxs
        ]
        rows += recs
        if n_tmpl < MIN_SHOTS:
            continue

        med_hf = np.median(s_hf[tmpl], axis=0)
        resid = s_hf - med_hf
        mad_hf = np.maximum(np.median(np.abs(resid[tmpl]), axis=0) * 1.4826, 2.0)
        s_lf = lf[idxs][:, :, m_lf]
        resid_lf = s_lf - np.median(s_lf[tmpl], axis=0)
        uw = hf[idxs][:, :, m_uw].mean(axis=2)
        uw_med = np.median(uw[tmpl], axis=0)
        wh = s_hf[:, :, m_wh].mean(axis=(1, 2))
        wh_med = np.median(wh[tmpl])
        wh_active = m_wh & (med_hf > np.percentile(med_hf[:, m_wh], 15) + 12.0)

        x = resid.reshape(len(idxs), -1)
        vt2 = np.linalg.svd(x[tmpl], full_matrices=False)[2][:2]
        pca2_res = np.sqrt(np.mean((x - (x @ vt2.T) @ vt2) ** 2, axis=1))

        asym = None
        if hf_asym_ref is not None:
            diff = s_hf - np.asarray(hf_asym_ref[idxs][:, :, m_hf], dtype=np.float32)
            both = tmpl & ~np.isnan(diff).all(axis=(1, 2))
            if both.sum() >= MIN_SHOTS:
                asym = diff - np.median(diff[both], axis=0)

        for k in np.flatnonzero(valid):
            tm = t_bins_ms[idxs[k]]
            r_hf = _smooth3(resid[k])
            it, jf = _peak(r_hf)
            # Broadband bursts also lift the LF bins; subtracting the HF excess leaves the coherent part.
            bb_excess = np.maximum(np.median(resid[k][:, m_bb], axis=1), 0.0)
            r_lf = _smooth3(resid_lf[k]) - bb_excess[:, None]
            il, jl = _peak(r_lf)
            recs[k].update(
                nb_excess_dB=float(r_hf[it, jf]),
                f_nb_MHz=float(f_hf[jf]),
                t_nb_ms=float(tm[it]),
                morph_z=float(np.sqrt(np.mean((r_hf / mad_hf) ** 2))),
                pca2_dB=float(pca2_res[k]),
                lf_coh_dB=float(r_lf[il, jl]),
                f_lf_MHz=float(f_lf[jl]),
                t_lf_ms=float(tm[il]),
                quiet_burst_dB=float(wh[k]) - float(wh_med),
                uw_dev_dB=float(np.max(np.abs(uw[k] - uw_med))),
            )
            if wh_active.any():
                recs[k]["quench_dB"] = float(np.min(np.where(wh_active, r_hf, 0.0)))
            if asym is not None and not np.isnan(asym[k]).all():
                recs[k]["spatial_asym_dB"] = float(np.max(np.abs(_smooth3(asym[k]))))

    rdf = df.merge(pd.DataFrame(rows), on="shot_idx", how="left")

    modes = list(Z_MODES)
    if rdf["spatial_asym_dB"].notna().any():
        modes.append(("asym", "spatial_asym_dB", 1.0, 1.5))
    zcols = [f"z_{name}" for name, *_ in modes]
    rdf[zcols] = np.nan
    for zcol, (_, col, sign, floor_mad) in zip(zcols, modes):
        for _, grp in rdf.groupby("run_key"):
            clean_v = grp.loc[grp["probe_flag"] == "CLEAN", col].dropna().to_numpy() * sign
            if len(clean_v) < MIN_SHOTS:
                continue
            med = float(np.median(clean_v))
            mad = max(float(np.median(np.abs(clean_v - med))) * 1.4826, floor_mad)
            rdf.loc[grp.index, zcol] = np.maximum((grp[col].to_numpy() * sign - med) / mad, 0.0)

    rdf["ch_max_z"] = rdf[zcols].max(axis=1)
    has_z = rdf["ch_max_z"].notna()
    rdf["ch_top_mode"] = ""
    rdf.loc[has_z, "ch_top_mode"] = rdf.loc[has_z, zcols].idxmax(axis=1).str.removeprefix("z_")
    return rdf


def _clean(rdf: pd.DataFrame) -> pd.DataFrame:
    return rdf[(rdf["probe_flag"] == "CLEAN") & (rdf["n_tmpl"] >= MIN_SHOTS)]


def summarize_wt_vs_bg(rdf: pd.DataFrame) -> pd.DataFrame:
    """Compare clean WT vs. BG blind anomaly rates and distributions within matched runs."""
    out_rows: list[dict[str, Any]] = []
    for rk, grp in _clean(rdf).groupby("run_key"):
        wt = grp[grp["condition"] == "WT"]
        bg = grp[grp["condition"] == "BG"]
        if min(len(wt), len(bg)) < MIN_SHOTS:
            continue
        w3 = int((wt["ch_max_z"] > 3.0).sum())
        b3 = int((bg["ch_max_z"] > 3.0).sum())
        _, p_fish = stats.fisher_exact([[w3, len(wt) - w3], [b3, len(bg) - b3]])
        for metric in BDOT_STAT_COLS:
            xw = wt[metric].dropna().to_numpy()
            xb = bg[metric].dropna().to_numpy()
            if min(len(xw), len(xb)) < MIN_SHOTS:
                continue
            _, p_mwu = stats.mannwhitneyu(xw, xb, alternative="two-sided")
            out_rows.append({
                "channel": grp["channel"].iloc[0],
                "run_key": rk,
                "n_wt": len(xw),
                "n_bg": len(xb),
                "wt_z3": w3,
                "bg_z3": b3,
                "p_fisher_z3": float(p_fish),
                "metric": metric,
                "med_wt": float(np.median(xw)),
                "med_bg": float(np.median(xb)),
                "p_mwu": float(p_mwu),
            })
    return pd.DataFrame(out_rows)


def summarize_xray_correlations(rdf: pd.DataFrame, min_n: int = 8) -> pd.DataFrame:
    """Spearman correlations between blind Bdot scores and X-ray metrics per clean run, without BG shots."""
    clean = _clean(rdf)
    out_rows: list[dict[str, Any]] = []
    for rk, grp in clean[(clean["condition"] != "BG") & (clean["xray_n_pulses"] >= 0)].groupby("run_key"):
        for bm in BDOT_STAT_COLS:
            for xm in XRAY_STAT_COLS:
                pair = grp[[bm, xm]].dropna()
                if len(pair) < min_n or np.std(pair[bm]) == 0 or np.std(pair[xm]) == 0:
                    continue
                rho, pval = stats.spearmanr(pair[bm], pair[xm])
                out_rows.append({
                    "channel": grp["channel"].iloc[0],
                    "run_key": rk,
                    "n": len(pair),
                    "bdot_metric": bm,
                    "xray_metric": xm,
                    "spearman_r": float(rho),
                    "p_value": float(pval),
                })
    return pd.DataFrame(out_rows)


def plot_contact_sheet(
    rows: pd.DataFrame,
    hf_ch: np.ndarray,
    t_bins_ms: np.ndarray,
    hf_freqs_mhz: np.ndarray,
    title: str,
    out_png: str,
    label: Callable[[pd.Series], str],
    ncols: int,
    row_height: float,
    mark_peak: bool = False,
) -> None:
    """One 0-2 GHz spectrogram per row of ``rows``, in order; ``mark_peak`` circles the narrowband peak."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(rows) == 0:
        return
    m_f = hf_freqs_mhz <= 2000.0
    nrows = int(np.ceil(len(rows) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, row_height * nrows), squeeze=False)
    for ax, (_, row) in zip(axes.flat, rows.iterrows()):
        idx = int(row["shot_idx"])
        # hf_ch is stored (n_shots, n_time_bins, n_freqs); pcolormesh wants (n_freqs, n_time_bins).
        ax.pcolormesh(
            t_bins_ms[idx], hf_freqs_mhz[m_f], hf_ch[idx][:, m_f].T,
            vmin=-95, vmax=-30, shading="auto", cmap="inferno",
        )
        if mark_peak:
            ax.plot(row["t_nb_ms"], row["f_nb_MHz"], "co", ms=5, mfc="none", mew=1.4)
        ax.set_title(label(row), fontsize=7.5)
        ax.tick_params(labelsize=6)
    for ax in axes.flat[len(rows):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def _top_label(row: pd.Series) -> str:
    return (
        f"#{int(row['bdot_shot'])} {row['condition']} [{row['run_key'].split('__t0')[0]}]\n"
        f"z={row['ch_max_z']:.1f} ({row['ch_top_mode']}) nb={row['nb_excess_dB']:+.0f}dB"
    )


def _run_label(row: pd.Series) -> str:
    return f"sh{int(row['bdot_shot']):02d} {row['condition']} z={row['ch_max_z']:.1f} {row['ch_top_mode']}"


def _write_table(frames: list[pd.DataFrame], path: str, label: str) -> None:
    frames = [f for f in frames if len(f)]
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(path, index=False)
        print(f"Saved {label} to: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-probe blind anomaly screening & WT/BG/X-ray audit on cached spectrograms.")
    parser.add_argument("--subset", choices=["octnov", "dec", "all"], default="octnov")
    parser.add_argument("--npz", default=None, help="Path to bdot_spectrograms_<subset>.npz")
    parser.add_argument("--index-csv", default=None, help="Path to bdot_spectrograms_<subset>_index.csv")
    parser.add_argument("--out-csv", default=None, help="Output per-channel anomaly CSV path")
    parser.add_argument("--channels", nargs="+", default=None, help="Subset of cached channels to evaluate")
    parser.add_argument("--asym-pair", nargs=2, default=(None, None), metavar=("PROBE_CH", "REF_CH"), help="Optional channel pair for spatial asymmetry (e.g. C3 C1)")
    parser.add_argument("--contact-sheets", action="store_true", help="Write Top-24 and per-run contact-sheet PNGs")
    args = parser.parse_args()

    out_dir = str(output_path("2024-eRing"))
    npz_path = args.npz or os.path.join(out_dir, f"bdot_spectrograms_{args.subset}.npz")
    idx_path = args.index_csv or os.path.join(out_dir, f"bdot_spectrograms_{args.subset}_index.csv")
    out_csv = args.out_csv or os.path.join(out_dir, f"bdot_anomalies_{args.subset}.csv")

    df = pd.read_csv(idx_path)
    df["run_key"] = df.apply(make_run_key, axis=1)
    df["probe_flag"] = df.apply(classify_probe_flag, axis=1)

    with np.load(npz_path) as npz:
        hf_db = npz["hf_db"]
        lf_db = npz["lf_db"]
        t_bins_ms = npz["t_bins_ms"]
        hf_freqs_mhz = npz["hf_freqs_mhz"]
        lf_freqs_mhz = npz["lf_freqs_mhz"]
        cached_chs = npz["channel_names"].tolist()

    eval_chs = args.channels or cached_chs
    probe_ch, ref_ch = args.asym_pair
    missing = {*eval_chs, probe_ch, ref_ch} - {None, *cached_chs}
    if missing:
        raise ValueError(f"Channels {sorted(missing)} not present in cached channels {cached_chs}")

    all_rdfs, wt_bg_tables, xr_tables = [], [], []
    cs_dir = os.path.join(out_dir, "contact_sheets", args.subset)
    for ch in eval_chs:
        hf_ch = hf_db[:, cached_chs.index(ch)]
        lf_ch = lf_db[:, cached_chs.index(ch)]
        ref = hf_db[:, cached_chs.index(ref_ch)] if ch == probe_ch else None
        rdf = score_channel_anomalies(df, hf_ch, lf_ch, t_bins_ms, hf_freqs_mhz, lf_freqs_mhz, ch, hf_asym_ref=ref)
        all_rdfs.append(rdf)
        wt_bg_tables.append(summarize_wt_vs_bg(rdf))
        xr_tables.append(summarize_xray_correlations(rdf))

        if args.contact_sheets:
            ranked = rdf.sort_values("ch_max_z", ascending=False)
            plot_contact_sheet(
                _clean(ranked).head(24), hf_ch, t_bins_ms, hf_freqs_mhz,
                f"Top 24 Blind Bdot Anomalies ({args.subset} {ch})", os.path.join(cs_dir, f"TOP24_{ch}.png"),
                _top_label, ncols=4, row_height=3.0, mark_peak=True,
            )
            for rk, grp in ranked.groupby("run_key", sort=False):
                if len(grp) < 6:
                    continue
                safe_rk = re.sub(r"[^A-Za-z0-9_.-]+", "_", rk)
                plot_contact_sheet(
                    grp, hf_ch, t_bins_ms, hf_freqs_mhz,
                    f"Run Contact Sheet: {rk} [{ch}] (n={len(grp)})", os.path.join(cs_dir, ch, f"run_{safe_rk}.png"),
                    _run_label, ncols=6, row_height=2.3,
                )

    _write_table(all_rdfs, out_csv, "anomaly scores")
    _write_table(wt_bg_tables, os.path.join(out_dir, f"bdot_wt_vs_bg_{args.subset}.csv"), "WT-vs-BG summary")
    _write_table(xr_tables, os.path.join(out_dir, f"bdot_xray_corr_{args.subset}.csv"), "X-ray correlation summary")


if __name__ == "__main__":
    main()
