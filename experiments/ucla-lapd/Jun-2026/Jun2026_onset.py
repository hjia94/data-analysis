"""Jun-2026 instability onset time, linear growth rate, and fine frequency.

Onset time and frequency come from each run's stationary ion-saturation-current
(Isat) reference channel (:data:`ONSET_RUNS`):

1. Sliding Hann-weighted linearly detrended relative RMS envelope
   ``dI/I_rms(t)`` on ``[0.0, 5.0] ms`` (downsampled to 100 kHz, 0.50 ms Hann
   window = 0.25 ms FWHM, 0.05 ms step -- suppresses 2f phase ripple).
2. Per-shot instability onset time ``t_onset`` (first sustained crossing of
   ``ONSET_THRESH = 1.5%`` after ``t >= 0.4 ms``) and unstable shot fraction.
3. High-resolution post-onset dominant frequency ``f_peak_hz``, spectral FWHM,
   Rayleigh resolution ``f_rayleigh_hz = 1 / T_win``, and peak-to-median SNR
   via zero-padded full-window Hann FFT (``1/T_win ~ 300-770 Hz`` depending on
   post-onset window length ``1.3-3.3 ms``, parabolically refined around the
   peak; note ``f_fwhm_hz`` has a Hann window floor of ``~1.44 / T_win``).

The growth rate ``gamma`` [s^-1] comes from the P33 Mach probe's Isat tips only
(:data:`GROWTH_CHANS`), fitted per shot on the mode-band envelope
(:func:`data_analysis.signal.fit_mode_growth`). Where P33 scans, only positions
whose shaft stays clear of the column core are fitted (:func:`shaft_clear`): with
the shaft across the core the probe changes the mode it measures. That leaves
r >= 4 cm, so this is the growth rate at about 4 cm, not at the mode's amplitude
peak, and "no mode" means none at that radius. Pooling all runs at one gas-puff
setting gives the campaign value (:func:`campaign_growth_by_puff`): the discharge
and bias settings are identical across the four days, so runs are not
distinguished.

The onset time and frequency of runs 08-14 and 32 are NOT restricted this way:
their P29-R reference shots are spread over every P33 position, so they mix the
disturbed and undisturbed states (``unstable_frac`` above all).

Writes ``onset_summary_jun2026.npz`` into ``DATA_DIR`` so downstream profile
and dispersion modules (e.g. pre- vs. post-onset IV sweep selection) can load
the exact onset timing without re-reading raw HDF5 files.

    .venv/Scripts/python.exe experiments/ucla-lapd/Jun-2026/Jun2026_onset.py
"""

import datetime
import os
from typing import NamedTuple

import numpy as np
from tqdm import tqdm

from data_analysis.io import (
    moving_group,
    open_lapd,
    parse_gas_puff,
    position_shots,
    probe_channel_map,
)
from data_analysis.signal import (
    MODE_GROWTH_MIN_RISE_PERIODS,
    clip_time_window,
    detect_onset_time,
    dominant_frequency,
    finite_row_mask,
    fit_mode_growth,
    mode_band_envelope,
    mode_growth_resolution_limit,
    sliding_detrended_rms,
)
from data_analysis.utils import (
    find_run_hdf5 as run_ifn,
    merge_save_npz,
    pack_npz_entries,
    prepare_incremental_npz,
)

# --- Campaign defaults ------------------------------------------------------
DATA_DIR = r"D:\data\LAPD\jun2026-jia"
OUT_NAME = "onset_summary_jun2026.npz"

TMIN_MS, TMAX_MS = 0.0, 5.0          # bias-on window [ms]
TARGET_DT_S = 1e-5                   # 100 kHz block-mean working rate (dt = 10 us)
WIN_S = 0.50e-3                      # 0.50 ms Hann window (FWHM = 0.25 ms, ~2 periods)
STEP_S = 0.05e-3                     # 0.05 ms envelope step
ONSET_THRESH = 0.015                 # 1.5% relative RMS onset threshold
T_MIN_ONSET_MS = 0.4                 # skip t=0 bias turn-on transient [ms]
SUSTAIN_BINS = 2                     # 2 consecutive bins (= 0.10 ms) sustained
FBAND_HZ = (1500.0, 12000.0)         # fundamental mode search band [Hz]
FREQ_PAD_FACTOR = 4                  # zero-padding factor for peak interpolation
CHUNK_SHOTS = 60                     # shots read per HDF5 chunk (caps peak RAM)
DEFAULT_MAX_SHOTS = 120              # evenly spaced cap per run (None = all shots)

# --- Growth rate -------------------------------------------------------------
GROWTH_T_READ_MS = (-1.5, 6.0)       # read margin: the mode-band filters ring at both ends
GROWTH_T_SPAN_MS = (0.4, 4.8)        # fitted span: after the bias turn-on step, before turn-off at 5 ms
GROWTH_T_SAT_MS = 3.8                # saturated level = median envelope after this
# One window for every run so their spectra compare (the reference-channel spectrum starts
# at each run's own onset). At 24-25 ms puff, onset ~2.7 ms, it still holds the late rise.
GROWTH_PSD_T_MS = (2.5, 4.8)
GROWTH_R_MAX_CM = 10.0               # a scanning probe is searched for the mode inside this radius of (0, 0)
GROWTH_R_TOL_CM = 0.05               # grid points sit on a radius to float32 precision
GROWTH_MAX_POS = 120                 # positions read per scanning probe (all shots at each)
# The P33 Mach probe changes the mode when its shaft lies across the column core. Run 32
# (35 ms puff), mode amplitude at the parked P29-R probe against the P33 tip: 4.2-4.5% for
# every tip x <= -1 cm in the rows |y| <= 1 cm (out to x = -20), 5.9-6.1% for x >= +4, and
# 5.7-6.3% in the rows |y| >= 4. The Day-2 lines step at the same tip x, with either sign
# (45 ms: 0.4% -> 2.2%; 30 ms: 3.5% -> 1.7%). So the shaft enters from +x, and a tip at
# x >= 0 with r >= this is the undisturbed state. The swept P29 probe has no such effect on
# P33 (runs 00-05, 07).
P33_CLEAR_R_CM = 4.0
# Of the shaft-clear positions, growth is fitted only where the saturated amplitude is at
# least this fraction of the largest: the amplitude falls outward from 4 cm.
GROWTH_PEAK_FRAC = 0.5
GROWTH_MIN_OK_FRAC = 0.20            # fewer shots than this with a fit: mode not detected in that run
F0_MIN_SNR = 8.0                     # below this the spectral peak is not the mode ...
F0_FALLBACK_HZ = 4000.0              # ... and a no-mode run is searched in the campaign's mode band


class OnsetRunSpec(NamedTuple):
    """Stationary reference channel specification for one campaign run."""
    run_num: str
    group: str
    scope: str
    chan: str
    b0_g: float
    probe_label: str
    gas_puff_ms: float | None = None  # None -> parse from HDF5 run description


# Verified against raw HDF5 attributes (Runs 00-14, 26-32).
# Note: Run 31 filename says 800G, but its HDF5 run description is uniform 600G.
ONSET_RUNS = (
    # Day-1 gas-puff scan (IV lines at P29; stationary MP@P33 Isat-X- ref)
    OnsetRunSpec("06", "puff_day1", "machscope", "C2", 800.0, "P33 MP-X-", 23.0),
    OnsetRunSpec("00", "puff_day1", "machscope", "C2", 800.0, "P33 MP-X-", 24.0),
    OnsetRunSpec("01", "puff_day1", "machscope", "C2", 800.0, "P33 MP-X-", 25.0),
    OnsetRunSpec("02", "puff_day1", "machscope", "C2", 800.0, "P33 MP-X-", 30.0),
    # Day-1 Isat plane (P29 moving): the only run at 32 ms puff
    OnsetRunSpec("07", "puff_day1", "machscope", "C2", 800.0, "P33 MP-Y+", 32.0),
    OnsetRunSpec("03", "puff_day1", "machscope", "C2", 800.0, "P33 MP-X-", 35.0),
    OnsetRunSpec("04", "puff_day1", "machscope", "C2", 800.0, "P33 MP-X-", 40.0),
    OnsetRunSpec("05", "puff_day1", "machscope", "C2", 800.0, "P33 MP-X-", 45.0),
    # Day-2 gas-puff scan (Mach lines at P33; stationary LP@P29-R ref)
    OnsetRunSpec("08", "puff_day2", "lpscope", "C3", 800.0, "P29-R LP", 23.0),
    OnsetRunSpec("09", "puff_day2", "lpscope", "C3", 800.0, "P29-R LP", 24.0),
    OnsetRunSpec("10", "puff_day2", "lpscope", "C3", 800.0, "P29-R LP", 25.0),
    OnsetRunSpec("11", "puff_day2", "lpscope", "C3", 800.0, "P29-R LP", 30.0),
    OnsetRunSpec("12", "puff_day2", "lpscope", "C3", 800.0, "P29-R LP", 35.0),
    OnsetRunSpec("13", "puff_day2", "lpscope", "C3", 800.0, "P29-R LP", 40.0),
    OnsetRunSpec("14", "puff_day2", "lpscope", "C3", 800.0, "P29-R LP", 45.0),
    # Magnetic-field & 2D mode scans (stationary P25-L or P33-X+ ref)
    OnsetRunSpec("28", "b0_scan", "scope", "C5", 600.0, "P33 MP-X+"),
    OnsetRunSpec("31", "b0_scan", "lpscope", "C3", 600.0, "P25-L LP"),
    OnsetRunSpec("26", "b0_scan", "lpscope", "C3", 800.0, "P25-L LP"),
    OnsetRunSpec("27", "b0_scan", "scope", "C5", 800.0, "P33 MP-X+"),
    OnsetRunSpec("29", "b0_scan", "scope", "C5", 800.0, "P33 MP-X+"),
    OnsetRunSpec("30", "b0_scan", "scope", "C5", 1000.0, "P33 MP-X+"),
    OnsetRunSpec("32", "b0_scan", "scope", "C8", 800.0, "P29-R LP"),
)
ONSET_RUN_MAP = {spec.run_num: spec for spec in ONSET_RUNS}


# ``(scope, P33 Mach-probe Isat tips)`` per run. One port for the whole campaign: the ports
# disagree even undisturbed, so mixing them would mix an axial (or column-centre) difference
# into the puff trend. At 45 ms puff the parked P29-R probe (r ~ 5 cm) reads a 2.2% mode in
# every shot while shaft-clear P33 at 4-5 cm reads 0.4%: "no mode" in this table at 45 ms is
# a statement about P33 at 4 cm, not about the plasma. Runs 26 and 31 recorded no P33 Isat.
# Whether P33 scans, and on which drive, is read from each file (probe_channel_map).
# machscope C1 (X+) is described but holds no shots in runs 00-14.
GROWTH_CHANS = {
    **{r: ("machscope", ("C2", "C3", "C4"))
       for r in ("06", "00", "01", "02", "03", "04", "05", "08", "09", "10", "11", "12", "13", "14")},
    "07": ("machscope", ("C2",)),
    **{r: ("scope", ("C5", "C6")) for r in ("27", "28", "29", "30")},
    "32": ("scope", ("C1", "C2", "C3", "C4", "C5", "C6")),
}


class RunGrowth(NamedTuple):
    """One run's P33 growth fit reduced over its shots; stored as ``<run>__growth_<field>``."""
    moving: bool            # scanning: fitted only at shaft-clear positions within GROWTH_PEAK_FRAC of their largest amplitude
    n_shots: int            # shot-tips reduced over (after those cuts)
    ok_frac: float          # of those, the fraction with a fit; < GROWTH_MIN_OK_FRAC means mode not detected
    gamma_s: float          # median over fitted shots; reads high when rise_periods is short
    gamma_late_s: float     # fit cutoff 0.65 instead of 0.30 of saturation
    rise_periods: float
    sat_amp: float          # relative mode amplitude over the reduced shots
    peak_amp: float         # scanning only: largest per-position sat_amp over shaft-clear positions (not the mode's peak); NaN when parked
    r_peak_cm: float        # scanning only: radius of that position about (0, 0); NaN when parked
    f0_hz: float

    @property
    def detected(self):
        return self.ok_frac >= GROWTH_MIN_OK_FRAC


class PooledGrowth(NamedTuple):
    """Growth rate over several runs [s^-1]; read :attr:`state` before any float."""
    gamma_s: float          # finite only when state == "resolved"
    lower_bound_s: float    # finite only when state == "bound"
    lo_s: float             # min over runs, or the cutoff-0.65 median when that is lower
    hi_s: float
    n_runs: int
    n_detected: int

    @property
    def state(self):
        """``"unmeasured"`` (no P33 Isat), ``"none"`` (no run detects the mode), ``"bound"`` (faster than the fit resolves) or ``"resolved"``."""
        if self.n_runs == 0:
            return "unmeasured"
        if self.n_detected == 0:
            return "none"
        return "bound" if np.isfinite(self.lower_bound_s) else "resolved"

    @property
    def partial(self):
        """The mode appears in some runs only."""
        return 0 < self.n_detected < self.n_runs

    def npz_fields(self, stem):
        """The value with what it takes to read it -> ``{<stem>_s, <stem>_state, <stem>_lower_bound_s, <stem>_lo_s, <stem>_hi_s}``."""
        return {f"{stem}_s": self.gamma_s, f"{stem}_state": self.state,
                f"{stem}_lower_bound_s": self.lower_bound_s, f"{stem}_lo_s": self.lo_s, f"{stem}_hi_s": self.hi_s}


def pool_growth(fits):
    """Pool :class:`RunGrowth` records, one vote per run -> :class:`PooledGrowth`."""
    nan = float("nan")
    det = [s for s in fits if s.detected]
    if not det:
        return PooledGrowth(nan, nan, nan, nan, len(fits), 0)
    if np.median([s.rise_periods for s in det]) < MODE_GROWTH_MIN_RISE_PERIODS:
        bound = float(np.median([mode_growth_resolution_limit(s.f0_hz) for s in det]))
        return PooledGrowth(nan, bound, nan, nan, len(fits), len(det))
    gam = np.array([s.gamma_s for s in det])
    late = np.array([s.gamma_late_s for s in det])
    late = late[np.isfinite(late)]
    lo = min(gam.min(), np.median(late)) if late.size else gam.min()
    return PooledGrowth(float(np.median(gam)), nan, float(lo), float(gam.max()), len(fits), len(det))


def shaft_clear(x_cm, y_cm):
    """P33 tip positions whose shaft does not lie across the column core -> bool mask (see ``P33_CLEAR_R_CM``)."""
    x_cm, y_cm = np.asarray(x_cm, dtype=float), np.asarray(y_cm, dtype=float)
    return (x_cm >= -GROWTH_R_TOL_CM) & (np.hypot(x_cm, y_cm) >= P33_CLEAR_R_CM - GROWTH_R_TOL_CM)


def drop_weak_parked(fits):
    """Drop parked-probe runs that sit where the mode is weak -> the :class:`RunGrowth` records to pool at one setting.

    A parked probe sits at one radius; it counts only if its amplitude reaches
    ``GROWTH_PEAK_FRAC`` of the largest a scan found at the same setting. With no
    scan that saw the mode there is nothing to place it against, and it is kept.
    """
    peaks = [s.peak_amp for s in fits if s.moving and s.detected]
    if not peaks:
        return fits
    return [s for s in fits if s.moving or s.sat_amp >= GROWTH_PEAK_FRAC * max(peaks)]


def _select_shots(all_shots, max_shots):
    """Evenly spaced deterministic shot subset (or all shots when ``max_shots`` is None)."""
    shots = np.asarray(all_shots, dtype=int)
    if max_shots is None or shots.size <= max_shots:
        return shots
    idx = np.linspace(0, shots.size - 1, int(max_shots), dtype=int)
    return shots[np.unique(idx)]


def _read_downsampled_windows(ifn, scope, chan, windows_ms, target_dt_s=TARGET_DT_S,
                              max_shots=DEFAULT_MAX_SHOTS, shots=None):
    """Read block-mean-downsampled shots over several time windows -> ``([(t_ds_s, stack_ds), ...], shot_nums, puff_ms)``.

    One pass over the raw records serves every window: decompressing a full record
    per shot is the cost, and the Day-1 records are 2.5M samples. ``shots`` (shot
    numbers) replaces the evenly spaced ``max_shots`` subset; a shot the scope never
    wrote comes back as a NaN row.
    """
    run = open_lapd(ifn)
    tarr = run.time_array(scope_name=scope)
    plans = []      # (first raw sample, blocks, raw samples per block, block-mean times) per window
    for tmin_ms, tmax_ms in windows_ms:
        i0, i1 = clip_time_window(tarr, tmin_ms, tmax_ms)
        t_clip = tarr[i0:i1]
        q = max(1, int(round(target_dt_s / float(t_clip[1] - t_clip[0]))))
        nblk = t_clip.size // q
        if nblk < 10:
            raise ValueError(f"{ifn}: clipped window too short after block-mean (q={q}, nblk={nblk})")
        plans.append((i0, nblk, q, t_clip[:nblk * q].reshape(nblk, q).mean(axis=1)))

    selected = (_select_shots(run.shots(scope_name=scope), max_shots) if shots is None
                else np.asarray(shots, dtype=int))

    chunks = [[] for _ in plans]
    kept_shots = []
    for start in range(0, selected.size, CHUNK_SHOTS):
        sub = selected[start:start + CHUNK_SHOTS]
        stack, _ = run.channel(chan, scope_name=scope, shots=sub.tolist())
        if stack is None or stack.size == 0:
            continue
        for out, (i0, nblk, q, _) in zip(chunks, plans):
            clipped = np.asarray(stack[:, i0:i0 + nblk * q], dtype=float)
            out.append(clipped.reshape(clipped.shape[0], nblk, q).mean(axis=2))
        kept_shots.append(sub[:stack.shape[0]])

    if not kept_shots:
        raise ValueError(f"{ifn}: could not read any shots for {scope}/{chan}")

    puff = parse_gas_puff(run.description().raw)
    puff_ms = float(puff[1]) if puff is not None else np.nan
    windows = [(plan[3], np.vstack(out)) for plan, out in zip(plans, chunks)]
    return windows, np.concatenate(kept_shots), puff_ms


def _read_downsampled_window(ifn, scope, chan, tmin_ms=TMIN_MS, tmax_ms=TMAX_MS,
                             target_dt_s=TARGET_DT_S, max_shots=DEFAULT_MAX_SHOTS, shots=None):
    """One-window :func:`_read_downsampled_windows` -> ``(t_ds_s, stack_ds, shot_nums, puff_ms)``."""
    [(t_ds, stack_ds)], shot_nums, puff_ms = _read_downsampled_windows(
        ifn, scope, chan, ((tmin_ms, tmax_ms),), target_dt_s=target_dt_s, max_shots=max_shots, shots=shots)
    return t_ds, stack_ds, shot_nums, puff_ms


def analyze_envelope_stack(t_s, stack, *, win_s=WIN_S, step_s=STEP_S,
                           onset_thresh=ONSET_THRESH, t_min_onset_ms=T_MIN_ONSET_MS,
                           sustain=SUSTAIN_BINS, fband_hz=FBAND_HZ,
                           freq_pad_factor=FREQ_PAD_FACTOR):
    """Pure-array onset and dominant-frequency analysis on a shot stack.

    Separated from HDF5 I/O so unit tests can exercise the full campaign
    reduction directly on synthetic waveforms. The growth rate is not fitted
    on this broadband 0.5 ms envelope: it cannot follow growth faster than
    ~7 ms^-1 and counts spikes and harmonics as mode amplitude (see
    :func:`analyze_growth`).
    """
    t_s = np.asarray(t_s, dtype=float)
    stack = np.asarray(stack, dtype=float)
    if stack.ndim != 2 or stack.shape[1] != t_s.size:
        raise ValueError("stack must be 2-D (nshot, nt) matching t_s")

    dt_s = float(t_s[1] - t_s[0])
    t_env_s, env = sliding_detrended_rms(stack, t_s, win_s=win_s, step_s=step_s, normalize=True)
    t_env_ms = t_env_s * 1e3

    t_onset_s = detect_onset_time(
        t_env_s, env, threshold=onset_thresh, t_min=t_min_onset_ms * 1e-3, sustain=sustain
    )
    t_onset_ms = t_onset_s * 1e3

    nshot = stack.shape[0]
    post_mask = t_env_ms >= t_min_onset_ms
    # Peak relative RMS after t_min_onset_ms (excludes t=0 switching transient).
    peak_rel_rms = np.nanmax(env[:, post_mask], axis=1) if np.any(post_mask) else np.nanmax(env, axis=1)
    n_unstable = int(np.sum(np.isfinite(t_onset_ms)))

    # High-resolution post-onset dominant frequency.
    t_onset_med_ms = float(np.nanmedian(t_onset_ms)) if n_unstable > 0 else np.nan
    f_tmin_ms = min(max(t_onset_med_ms, 1.5), 3.5) if np.isfinite(t_onset_med_ms) else 1.5
    f_tmax_ms = min(float(t_s[-1] * 1e3), 4.8)
    f0, f1 = clip_time_window(t_s, f_tmin_ms, f_tmax_ms)
    f_win_dur_s = float((f1 - f0) * dt_s)
    f_rayleigh_hz = 1.0 / f_win_dur_s if f_win_dur_s > 0.0 else np.nan
    freq_res = dominant_frequency(
        stack[:, f0:f1], dt_s, fband=fband_hz, pad_factor=freq_pad_factor
    )

    def _quantiles(arr):
        fin = arr[np.isfinite(arr)]
        if fin.size == 0:
            return np.nan, np.nan, np.nan
        q25, med, q75 = np.percentile(fin, [25.0, 50.0, 75.0])
        return float(med), float(q25), float(q75)

    t_med, t_q25, t_q75 = _quantiles(t_onset_ms)
    pk_med, pk_q25, pk_q75 = _quantiles(peak_rel_rms)

    return {
        "n_shots": int(nshot),
        "n_unstable": n_unstable,
        "unstable_frac": float(n_unstable / nshot) if nshot > 0 else np.nan,
        "t_env_ms": t_env_ms,
        "env_med": np.nanmedian(env, axis=0),
        "env_q25": np.nanpercentile(env, 25.0, axis=0),
        "env_q75": np.nanpercentile(env, 75.0, axis=0),
        "t_onset_ms": t_onset_ms,
        "t_onset_med_ms": t_med,
        "t_onset_q25_ms": t_q25,
        "t_onset_q75_ms": t_q75,
        "peak_rel_rms": peak_rel_rms,
        "peak_rel_rms_med": pk_med,
        "peak_rel_rms_q25": pk_q25,
        "peak_rel_rms_q75": pk_q75,
        "f_win_tmin_ms": float(f_tmin_ms),
        "f_win_tmax_ms": float(f_tmax_ms),
        "f_rayleigh_hz": float(f_rayleigh_hz),
        "f_peak_hz": float(freq_res.f_peak_hz),
        "f_fwhm_hz": float(freq_res.f_fwhm_hz),
        "f_peak_snr": float(freq_res.peak_snr),
        "psd_freq_hz": freq_res.freq_hz,
        "psd_mean": freq_res.psd_mean,
    }


def _scan_shots(ifn, motion_group):
    """Scanning P33's shaft-clear shots near the axis -> ``(shot_nums, pos_index per shot, r_cm per position)``."""
    import Jun2026_IV as jiv    # here, not at module top: it pulls in matplotlib.pyplot for every importer of this module

    pos = jiv.read_lp_positions(ifn, motion_group_name=motion_group)
    xy = pos.pos_array[::pos.nshot]     # position-major rows: one per position
    r = np.hypot(xy["x"], xy["y"])
    usable = shaft_clear(xy["x"], xy["y"]) & (r < GROWTH_R_MAX_CM + GROWTH_R_TOL_CM)
    near = _select_shots(np.flatnonzero(usable), GROWTH_MAX_POS)
    shots = [position_shots(pos.shot_nums, int(p), pos.nshot) for p in near]
    return np.concatenate(shots), np.repeat(near, [len(s) for s in shots]), r


def analyze_growth(run_num, f0_hz, data_dir=DATA_DIR, max_shots=DEFAULT_MAX_SHOTS, preread=None):
    """Fit one run's :data:`GROWTH_CHANS` tips -> npz-ready dict (``growth_<RunGrowth field>`` + ``gamma_med_s``).

    ``preread`` = ``{(scope, chan): (t_s, stack, shot_nums)}`` over ``GROWTH_T_READ_MS`` for the
    default ``max_shots`` subset; used for a parked probe only, since a scan reads its own shots.
    """
    if run_num not in GROWTH_CHANS:
        return {"gamma_med_s": np.nan}
    scope, chans = GROWTH_CHANS[run_num]
    ifn = run_ifn(data_dir, run_num)
    motion_group = moving_group(probe_channel_map(ifn), (scope, chans[0]))
    shots = None
    if motion_group:
        shots, shot_pos, r_pos = _scan_shots(ifn, motion_group)
        pos_of_shot = dict(zip(shots.tolist(), shot_pos.tolist()))
    per_chan, pos, shot_of, chan_of, late = [], [], [], [], []
    for chan in chans:
        if shots is None and preread and (scope, chan) in preread:
            t_s, stack, kept = preread[(scope, chan)]
        else:
            t_s, stack, kept, _ = _read_downsampled_window(
                ifn, scope, chan, *GROWTH_T_READ_MS, max_shots=max_shots, shots=shots)
        good = finite_row_mask(stack)
        stack, kept = stack[good], kept[good]
        dt_s = float(t_s[1] - t_s[0])
        env = mode_band_envelope(stack, dt_s, f0_hz)
        i0, i1 = clip_time_window(t_s, *GROWTH_T_SPAN_MS)
        per_chan.append(fit_mode_growth(t_s[i0:i1], env[:, i0:i1], f0_hz, GROWTH_T_SAT_MS * 1e-3))
        j0, j1 = clip_time_window(t_s, *GROWTH_PSD_T_MS)
        late.append(stack[:, j0:j1])
        shot_of.append(kept)
        chan_of.append(np.full(kept.size, chan))
        if motion_group:
            pos.append([pos_of_shot[int(s)] for s in kept])
    # Tips of one probe share its position and shots: pool their shots.
    gamma, gamma_late, rise, sat, ok = (np.concatenate(col) for col in zip(*per_chan))
    shot_of, chan_of, late = (np.concatenate(a) for a in (shot_of, chan_of, late))

    peak_amp = r_peak_cm = np.nan
    if motion_group:
        pos = np.concatenate(pos)
        ids = np.unique(pos)
        amp = np.array([np.median(sat[pos == p]) for p in ids])     # per position, over its shots and tips
        peak_amp, r_peak_cm = float(amp.max()), float(r_pos[ids[amp.argmax()]])
        at_peak = np.isin(pos, ids[amp >= GROWTH_PEAK_FRAC * peak_amp])
        gamma, gamma_late, rise, sat, ok, shot_of, chan_of, late = (
            a[at_peak] for a in (gamma, gamma_late, rise, sat, ok, shot_of, chan_of, late))

    def med_ok(a):
        a = a[ok & np.isfinite(a)]
        return float(np.median(a)) if a.size else np.nan

    fit = RunGrowth(motion_group is not None, int(ok.size), float(ok.mean()), med_ok(gamma),
                    med_ok(gamma_late), med_ok(rise), float(np.median(sat)), peak_amp, r_peak_cm, float(f0_hz))
    res = {f"growth_{f}": v for f, v in fit._asdict().items()}
    # For figures that show what the fit saw. The shot is the one nearest the median
    # saturated amplitude over every reduced shot, fitted or not, so where the mode appears
    # in a minority of shots it shows none. The spectrum is of I/<I> per shot: tips at
    # different radii sit on different DC levels.
    rep = int(np.argmin(np.abs(sat - np.median(sat))))
    psd = dominant_frequency(late / late.mean(axis=1, keepdims=True), dt_s,
                             fband=FBAND_HZ, pad_factor=FREQ_PAD_FACTOR)
    res.update(growth_rep_chan=str(chan_of[rep]), growth_rep_shot=int(shot_of[rep]),
               growth_psd_freq_hz=psd.freq_hz, growth_psd_mean=psd.psd_mean)
    # This run alone, for the scripts that read the key straight from the npz. NaN unless
    # resolved, so none of them can take a saturated reading for a rate. A parked probe's
    # value is at its own radius, where the mode may be weak: campaign_growth_by_puff drops those.
    res["gamma_med_s"] = pool_growth([fit]).gamma_s
    return res


def _stored_growth(npz, run_num):
    """One run's :class:`RunGrowth` from an open onset npz, or ``None`` if it has no P33 Isat."""
    if f"{run_num}__growth_gamma_s" not in npz.files:
        return None
    return RunGrowth(*(npz[f"{run_num}__growth_{f}"].item() for f in RunGrowth._fields))


def campaign_growth_by_puff(npz_path=None, b0_g=800.0):
    """Undisturbed P33 growth rate (r ~ 4 cm), pooled over every run at one field -> ``{puff_ms: PooledGrowth}``, ascending puff."""
    by_puff = {}
    for row in load_onset_table(npz_path).values():
        if row["growth_fit"] and row["b0_g"] == b0_g:
            by_puff.setdefault(row["gas_puff_ms"], []).append(row["growth_fit"])
    return {puff: pool_growth(drop_weak_parked(by_puff[puff])) for puff in sorted(by_puff)}


def onset_threshold_band(by_puff):
    """Gas-puff range ``(lo, hi)`` [ms] over which onset depends on the run, or ``None``.

    From the highest setting where no run sees the mode to the lowest where
    all do: the threshold in a :func:`campaign_growth_by_puff` result is a band, not a line.
    """
    full = [p for p, g in by_puff.items() if g.n_detected == g.n_runs]
    none = [p for p, g in by_puff.items() if g.state == "none" and full and p < min(full)]
    return (max(none), min(full)) if none else None


def analyze_run(spec, data_dir=DATA_DIR, max_shots=DEFAULT_MAX_SHOTS):
    """Read one campaign run and compute its onset, growth-rate, and frequency summary."""
    ifn = run_ifn(data_dir, spec.run_num)
    # Where the onset reference is itself a P33 growth tip (12 of 22 runs), take the growth
    # window from the same pass instead of reading the channel again.
    growth_scope, growth_chans = GROWTH_CHANS.get(spec.run_num, (None, ()))
    shared = spec.scope == growth_scope and spec.chan in growth_chans
    windows, shot_nums, parsed_puff = _read_downsampled_windows(
        ifn, spec.scope, spec.chan, ((TMIN_MS, TMAX_MS),) + ((GROWTH_T_READ_MS,) if shared else ()),
        max_shots=max_shots)
    t_ds, stack_ds = windows[0]
    preread = {(spec.scope, spec.chan): (*windows[1], shot_nums)} if shared else None
    res = analyze_envelope_stack(t_ds, stack_ds)
    f0_hz = res["f_peak_hz"] if res["f_peak_snr"] >= F0_MIN_SNR else F0_FALLBACK_HZ
    res.update(analyze_growth(spec.run_num, f0_hz, data_dir=data_dir, max_shots=max_shots, preread=preread))
    res["shot_nums"] = shot_nums
    res["source_file"] = os.path.basename(ifn)
    res["group"] = spec.group
    res["scope"] = spec.scope
    res["chan"] = spec.chan
    res["probe_label"] = spec.probe_label
    res["b0_g"] = float(spec.b0_g)
    res["gas_puff_ms"] = float(spec.gas_puff_ms) if spec.gas_puff_ms is not None else float(parsed_puff)
    return res


def _run_settings_dict(max_shots):
    """Per-run analysis settings persisted under ``<run>__*`` for staleness checks."""
    return {
        "onset_thresh": float(ONSET_THRESH),
        "win_ms": float(WIN_S * 1e3),
        "step_ms": float(STEP_S * 1e3),
        "t_min_onset_ms": float(T_MIN_ONSET_MS),
        "sustain_bins": int(SUSTAIN_BINS),
        "max_shots": -1 if max_shots is None else int(max_shots),
        "growth_t_span_ms": np.array(GROWTH_T_SPAN_MS, dtype=float),
        "growth_t_sat_ms": float(GROWTH_T_SAT_MS),
        "growth_psd_t_ms": np.array(GROWTH_PSD_T_MS, dtype=float),
        "growth_r_max_cm": float(GROWTH_R_MAX_CM),
        "growth_clear_r_cm": float(P33_CLEAR_R_CM),
        "growth_max_pos": int(GROWTH_MAX_POS),
        "growth_peak_frac": float(GROWTH_PEAK_FRAC),
        # The two pool_growth thresholds: the stored gamma_med_s is stale if either moves.
        "growth_min_ok_frac": float(GROWTH_MIN_OK_FRAC),
        "growth_min_rise_periods": float(MODE_GROWTH_MIN_RISE_PERIODS),
    }


def batch_all(data_dir=DATA_DIR, runs=None, max_shots=DEFAULT_MAX_SHOTS,
              out_path=None, overwrite=False):
    """Run onset/growth/frequency extraction across :data:`ONSET_RUNS` -> npz path.

    ``runs`` may be a subset of run numbers (e.g. ``["06", "00", "02"]``).
    Settings are stored **per run** (``<run>__onset_thresh``, ``<run>__win_ms``,
    etc.) so merging never mislabels earlier runs. When ``overwrite=False``,
    already-stored requested runs are validated against the current settings
    and any mismatch raises :class:`ValueError` up front. When
    ``overwrite=True``, passing ``runs=None`` rebuilds the whole file while
    passing a subset replaces only those runs' keys (preserving other runs).
    """
    specs = (ONSET_RUNS if runs is None
             else tuple(ONSET_RUN_MAP[r] for r in runs))
    out_path = out_path or os.path.join(data_dir, OUT_NAME)
    want = _run_settings_dict(max_shots)
    existing_runs, drop_keys = prepare_incremental_npz(
        out_path, [s.run_num for s in specs], "__t_onset_med_ms",
        overwrite=overwrite, full_overwrite=(runs is None), want=want,
    )
    # Drop legacy file-level setting keys if present; settings live per run.
    drop_keys.extend(["onset_thresh", "win_ms", "step_ms", "t_min_onset_ms", "sustain_bins"])

    payload = {
        "updated": np.str_(datetime.datetime.now().isoformat(timespec="seconds")),
    }
    ran_any = False
    for spec in tqdm(specs, desc="Onset batch", unit="run"):
        if spec.run_num in existing_runs:
            continue
        res = analyze_run(spec, data_dir=data_dir, max_shots=max_shots)
        payload.update(pack_npz_entries(spec.run_num, res))
        payload.update(pack_npz_entries(spec.run_num, want))
        ran_any = True

    if ran_any or not os.path.isfile(out_path):
        stale_keys = [k for k in drop_keys if k not in payload]
        merge_save_npz(out_path, payload, drop_keys=stale_keys)
        print(f"\nWrote {out_path}")
    return out_path


def load_onset_table(npz_path=None):
    """Load per-run scalar onset/growth/frequency summary rows -> dict keyed by run_num."""
    npz_path = npz_path or os.path.join(DATA_DIR, OUT_NAME)
    table = {}
    with np.load(npz_path) as d:
        run_nums = sorted({
            k.split("__", 1)[0] for k in d.files if k.endswith("__t_onset_med_ms")
        })
        for r in run_nums:
            table[r] = {
                "run_num": r,
                "group": str(d[f"{r}__group"]),
                "probe_label": str(d[f"{r}__probe_label"]),
                "gas_puff_ms": float(d[f"{r}__gas_puff_ms"]),
                "b0_g": float(d[f"{r}__b0_g"]),
                "n_shots": int(d[f"{r}__n_shots"]),
                "n_unstable": int(d[f"{r}__n_unstable"]),
                "unstable_frac": float(d[f"{r}__unstable_frac"]),
                "t_onset_med_ms": float(d[f"{r}__t_onset_med_ms"]),
                "t_onset_q25_ms": float(d[f"{r}__t_onset_q25_ms"]),
                "t_onset_q75_ms": float(d[f"{r}__t_onset_q75_ms"]),
                "peak_rel_rms_med": float(d[f"{r}__peak_rel_rms_med"]),
                "growth_fit": (fit := _stored_growth(d, r)),
                "growth": pool_growth([fit] if fit else []),
                "f_win_tmin_ms": float(d[f"{r}__f_win_tmin_ms"]),
                "f_win_tmax_ms": float(d[f"{r}__f_win_tmax_ms"]),
                "f_rayleigh_hz": (float(d[f"{r}__f_rayleigh_hz"])
                                  if f"{r}__f_rayleigh_hz" in d.files else np.nan),
                "f_peak_hz": float(d[f"{r}__f_peak_hz"]),
                "f_fwhm_hz": float(d[f"{r}__f_fwhm_hz"]),
                "f_peak_snr": float(d[f"{r}__f_peak_snr"]),
            }
    return table


def _fmt_growth(g):
    """One :class:`PooledGrowth` as text in ms^-1."""
    return {
        "unmeasured": "---",
        "none": "no mode",
        "bound": f"> {g.lower_bound_s * 1e-3:.1f}",
        "resolved": f"{g.gamma_s * 1e-3:.2f} ({g.lo_s * 1e-3:.2f}-{g.hi_s * 1e-3:.2f})",
    }[g.state]


def print_summary(npz_path=None):
    """Print a compact summary table grouped by campaign scan, then the campaign growth rates."""
    table = load_onset_table(npz_path)
    order = [s.run_num for s in ONSET_RUNS if s.run_num in table]
    extras = [r for r in sorted(table) if r not in order]
    last_group = None
    header = (
        f"{'Run':>3} {'Puff':>5} {'B0':>5} {'Ref':>9} {'Unst%':>6} "
        f"{'t_on [ms] (IQR)':>19} {'Peak%':>6} {'P33 gamma /ms (late-early)':>26} {'P33 at, amp, fitted':>24} "
        f"{'f0 [kHz]':>9} {'FWHM':>6} {'SNR':>6}"
    )
    for r in order + extras:
        row = table[r]
        if row["group"] != last_group:
            last_group = row["group"]
            print(f"\n=== {last_group} ===")
            print(header)
        t_str = (
            f"{row['t_onset_med_ms']:4.2f} ({row['t_onset_q25_ms']:4.2f}-{row['t_onset_q75_ms']:4.2f})"
            if np.isfinite(row["t_onset_med_ms"]) else "      ---          "
        )
        g_str = _fmt_growth(row["growth"])
        fit = row["growth_fit"]
        at_str = "" if fit is None else (
            f"{f'r={fit.r_peak_cm:.0f}cm' if fit.moving else 'parked'} "
            f"{fit.sat_amp * 100:5.2f}% {fit.ok_frac * 100:3.0f}% of {fit.n_shots}")
        f_str = f"{row['f_peak_hz']*1e-3:6.3f}" if np.isfinite(row["f_peak_hz"]) else "   ---"
        w_str = f"{row['f_fwhm_hz']*1e-3:5.2f}" if np.isfinite(row["f_fwhm_hz"]) else "  ---"
        snr_str = f"{row['f_peak_snr']:6.1f}" if np.isfinite(row["f_peak_snr"]) else "   ---"
        puff_str = f"{row['gas_puff_ms']:4.0f}m" if np.isfinite(row["gas_puff_ms"]) else "  ---"
        print(
            f"{r:>3} {puff_str:>5} {row['b0_g']:5.0f} {row['probe_label']:>9} "
            f"{row['unstable_frac']*100:5.1f}% {t_str:>19} "
            f"{row['peak_rel_rms_med']*100:5.2f}% {g_str:>26} {at_str:>24} "
            f"{f_str:>9} {w_str:>6} {snr_str:>6}"
        )

    print("\n=== Campaign growth rate, 800 G: undisturbed P33 (r ~ 4 cm), runs pooled per gas-puff setting ===")
    by_puff = campaign_growth_by_puff(npz_path)
    for puff, pooled in by_puff.items():
        print(f"{puff:4.0f} ms  {_fmt_growth(pooled)} [mode in {pooled.n_detected} of {pooled.n_runs} runs]")
    band = onset_threshold_band(by_puff)
    if band:
        print(f"onset threshold varies run to run between {band[0]:.0f} and {band[1]:.0f} ms")


if __name__ == "__main__":
    out = batch_all()
    print_summary(out)
