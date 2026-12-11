"""Aug-2026 swept LP: error bars for the center traces of ``<run>-iv-plane.npz``.

Two kinds, kept apart because they answer different questions:

- **Statistical** (shot-to-shot): from the single-shot fits already saved by
  ``Aug2026_IV.py``. Per position, the standard error over that mode's shots; the
  center value is a median over the positions within ``CENTER_R_CM``, so its error
  is taken as 1.2533 * sqrt(sum SEM_i^2) / n (the large-n standard error of a median,
  with each position's own scatter). This is what limits comparisons between modes,
  times and positions.
- **Systematic** (fit choices): every sweep is refitted with the alternatives that
  are as defensible as the pipeline's own choices, and the band is the range of
  the resulting center values (pipeline included):
  - Te: a straight line on ln(I - ion baseline) below Vp over 2-15 % and 10-50 % of
    the maximum electron current (the pipeline fits 5-30 % in linear current).
  - Vp: the tangent-intersection thresholds moved -- transition 30-50 % or 50-70 %
    (pipeline 40-60 %), e-sat > 70 % or > 90 % (pipeline > 80 %).
  - ne: each of those six, recalibrated to the interferometer exactly as
    ``Aug2026_IV.calibrate`` does (one factor per sweep from the y = 0 row), so
    only changes in the *profile shape* survive.
  This moves the absolute level but largely cancels in comparisons made with one
  method. A different Vp *definition* (the steepest point, max dI/dV) is reported
  separately as ``center_Vp_didv`` / ``center_ne_didv`` rather than folded into
  the band: it is a different quantity, about 18 V below the tangent intersection.

The same statistical error and band are also stored, per position rather than as
a median, for the summary figure's time-trace points (``Aug2026_IV_slider.POINTS``):
``point_{Vp,Te,ne}`` with ``_stat``, ``_lo``, ``_hi`` (shape point, mode, sweep).

And for every position on the y = 0 row (``row_*``, shape position, mode, sweep),
which the calibration needs fitted anyway; the figure shows Te, Vp and ne along
that row for one sweep (``--sweep``, default the one nearest mid-burst), per mode.

The alternative fits are :func:`langmuir.te_semilog`, :func:`langmuir.vp_tangent`
and :func:`langmuir.vp_didv`, on ``analyze_IV``'s own ion-subtracted curve.

Processes the y = 0 row, the positions within ``CENTER_R_CM`` of the origin and
the trace points, every sweep and mode (~5 s).

    .venv/bin/python experiments/ucla-lapd/Aug-2026/Aug2026_IV_errors.py 34 --workers 24

Output: ``<out-dir>/<run>-iv-errors.npz`` (``Aug2026_IV_slider.py`` picks it up) and
``<out-dir>/figures/<run>-iv-xline-y0-sweepNN.png``.
"""

import argparse
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data_analysis.io import open_lapd
from data_analysis.plasma.langmuir import analyze_IV, ne_from_esat, te_semilog, vp_didv, vp_tangent
from data_analysis.signal import line_integral

import Aug2026_IV as iv
from Aug2026_IV_slider import POINTS, nearest_position
from Aug2026_bdot import CH_I, OUT_DIR, run_file

CENTER_R_CM = 1.5                        # same as Aug2026_IV_slider's center trace
TE_WINDOWS = ((0.02, 0.15), (0.10, 0.50))
VP_THRESHOLDS = ((0.30, 0.50, 0.80), (0.50, 0.70, 0.80), (0.40, 0.60, 0.70), (0.40, 0.60, 0.90))
DIDV_SIGMA_V = 1.5                       # smoothing before locating the steepest point
NV = 1 + len(TE_WINDOWS) + len(VP_THRESHOLDS) + 1      # pipeline, Te alts, Vp alts, dI/dV


def variants(V, I):
    """(NV, 3) of (Vp, Te, ne_uncal): pipeline, Te alternatives, Vp alternatives, dI/dV."""
    out = np.full((NV, 3), np.nan)
    try:
        Vp, Te, ne, f = analyze_IV(V, I, details=True)
    except Exception:
        return out
    out[0] = Vp, Te, ne
    Vs, Isub, Ie = f["V"], f["I_sub"], f["I_esat"]
    j = 1
    for w in TE_WINDOWS:
        try:
            te = te_semilog(Vs, Isub, *w, Vp=Vp)
            out[j] = Vp, te, ne_from_esat(Ie, te)
        except Exception:
            pass
        j += 1
    for th in VP_THRESHOLDS:
        try:
            vp, ie = vp_tangent(Vs, Isub, trans=th[:2], esat=th[2])
            out[j] = vp, Te, ne_from_esat(ie, Te)
        except Exception:
            pass
        j += 1
    try:
        vp, ie = vp_didv(Vs, Isub, sigma_V=DIDV_SIGMA_V)
        out[j] = vp, Te, ne_from_esat(ie, Te)
    except Exception:
        pass
    return out


def position_job(args):
    path, shots, win, box = args
    warnings.simplefilter("ignore")
    run = open_lapd(path)
    V, _ = run.channel(iv.CH_LP_V, shots=shots, scope_name=iv.LP_SCOPE)
    I, _ = run.channel(iv.CH_LP_I, shots=shots, scope_name=iv.LP_SCOPE)
    Ia, _ = run.channel(CH_I[0], shots=shots, scope_name="bdot_scope")
    Ib, _ = run.channel(CH_I[1], shots=shots, scope_name="bdot_scope")
    mode = iv.antenna_mode(Ia, Ib)
    V = iv.smooth(V, box).mean(0)
    I = iv.smooth(I, box) * (iv.I_POLARITY / (iv.RESISTOR * iv.AREA_CM2))
    res = np.full((len(iv.MODES), len(win), NV, 3), np.nan)
    for m, name in enumerate(iv.MODES):
        sel = mode != "off" if name == "all" else mode == name
        if not sel.any():
            continue
        Im = I[sel].mean(0)
        for k, (a, b) in enumerate(win):
            res[m, k] = variants(V[a:b:iv.DECIMATE], Im[a:b:iv.DECIMATE])
    return res


def median_sem(sem):
    """Standard error of a median over positions, each with its own SEM (positions on axis 0)."""
    n = np.isfinite(sem).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, 1.2533 * np.sqrt(np.nansum(sem ** 2, 0)) / n, np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=int)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--sweep", type=int, help="sweep for the x-line figure (default: nearest mid-burst)")
    args = ap.parse_args()
    t0 = time.time()
    warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)       # edge positions with no fit
    warnings.filterwarnings("ignore", "Degrees of freedom", RuntimeWarning)  # < 2 shots fitted

    r = dict(np.load(args.out_dir / f"{args.run:02d}-iv-plane.npz"))
    path = run_file(args.run)
    groups, xy = iv.shot_groups(path)
    if not np.allclose(xy, r["xy"]):
        raise SystemExit("position list differs from the saved plane -- rerun Aug2026_IV.py first")
    run = open_lapd(path)
    V0, t = run.channel(iv.CH_LP_V, shots=groups[0], scope_name=iv.LP_SCOPE)
    box = int(round(1 / (iv.F_DRIVE * float(t[1] - t[0]))))
    win = iv.sweep_windows(iv.smooth(V0, box).mean(0))

    row = np.flatnonzero(np.abs(xy[:, 1]) < 0.05)
    row = row[np.argsort(xy[row, 0])]
    near = np.flatnonzero(np.hypot(*xy.T) <= CENTER_R_CM)
    pts = np.array([nearest_position(xy, p)[0] for p in POINTS])
    todo = np.union1d(np.union1d(row, near), pts)
    print(f"{path.name}: {len(todo)} positions (y = 0 row, {len(near)} within {CENTER_R_CM} cm, "
          f"{len(pts)} trace points), "
          f"{len(win)} sweeps, {NV} fit variants", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        out = list(ex.map(position_job, [(path, groups[i], win, box) for i in todo]))
    res = np.stack(out)                                     # (npos, nmode, nsweep, NV, 3)
    where = {int(i): j for j, i in enumerate(todo)}

    # The pipeline column must reproduce the saved plane exactly.
    for q, c in (("Vp", 0), ("Te", 1), ("ne_uncal", 2)):
        if not np.allclose(res[:, :, :, 0, c], r[q][todo], rtol=1e-6, equal_nan=True):
            raise SystemExit(f"pipeline {q} does not match the saved plane")

    # Recalibrate every variant the way Aug2026_IV.calibrate does.
    x = xy[row, 0]
    ne_all = res[[where[i] for i in row], 0, :, :, 2]          # (nrow, nsweep, NV), mode 'all'
    L = np.array([[line_integral(ne_all[:, k, v], x) for v in range(NV)] for k in range(len(win))])
    fac = r["cal_factor"][:, None] * L[:, :1] / L               # (nsweep, NV)
    ne_cal = res[..., 2] * fac[None, None]                       # (npos, nmode, nsweep, NV)

    ni = [where[i] for i in near]
    center = {q: np.nanmedian(a[ni], axis=0) for q, a in
              (("Vp", res[..., 0]), ("Te", res[..., 1]), ("ne", ne_cal))}    # (nmode, nsweep, NV)
    te_cols = [0, 1, 2]
    vp_cols = [0] + list(range(1 + len(TE_WINDOWS), 1 + len(TE_WINDOWS) + len(VP_THRESHOLDS)))
    ne_cols = list(range(NV - 1))                                # every variant but dI/dV
    band = {"Te": te_cols, "Vp": vp_cols, "ne": ne_cols}

    # Statistical: per-position SEM over that mode's shots, then the median's error.
    def sem_of(pos, q):
        """(npos, nmode, nsweep) standard error over each mode's shots."""
        e = np.full((len(pos), len(iv.MODES), len(win)), np.nan)
        for m, name in enumerate(iv.MODES):
            sel = (r["mode"][pos] != "") if name == "all" else (r["mode"][pos] == name)
            vals = np.where(sel[..., None], r[f"shot_{q}"][pos], np.nan)         # (npos, nshot, nsweep)
            cnt = np.isfinite(vals).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                sem = np.nanstd(vals, 1, ddof=1) / np.sqrt(cnt)
            sem[cnt < 2] = np.nan
            e[:, m] = sem
        return e
    stat = {q: median_sem(sem_of(near, q)) for q in ("Vp", "Te", "ne")}

    save = dict(run=args.run, modes=r["modes"], t_mid=r["t_mid"], center_r_cm=CENTER_R_CM,
                near=near, row=row, te_windows=np.array(TE_WINDOWS), vp_thresholds=np.array(VP_THRESHOLDS),
                cal_factor_variants=fac)
    for q in ("Vp", "Te", "ne"):
        c = center[q]
        save[f"center_{q}"] = c[..., 0]
        save[f"center_{q}_stat"] = stat[q]
        save[f"center_{q}_lo"] = np.nanmin(c[..., band[q]], -1)
        save[f"center_{q}_hi"] = np.nanmax(c[..., band[q]], -1)
        save[f"center_{q}_variants"] = c
    pi = [where[i] for i in pts]
    point = {"Vp": res[pi, ..., 0], "Te": res[pi, ..., 1], "ne": ne_cal[pi]}    # (npt, nmode, nsweep, NV)
    save["point_idx"] = pts
    for q in ("Vp", "Te", "ne"):
        save[f"point_{q}"] = point[q][..., 0]
        save[f"point_{q}_stat"] = sem_of(pts, q)
        save[f"point_{q}_lo"] = np.nanmin(point[q][..., band[q]], -1)
        save[f"point_{q}_hi"] = np.nanmax(point[q][..., band[q]], -1)
    ri = [where[i] for i in row]
    along = {"Vp": res[ri, ..., 0], "Te": res[ri, ..., 1], "ne": ne_cal[ri]}     # (nrow, nmode, nsweep, NV)
    save["row_x"] = x
    for q in ("Vp", "Te", "ne"):
        save[f"row_{q}"] = along[q][..., 0]
        save[f"row_{q}_stat"] = sem_of(row, q)
        save[f"row_{q}_lo"] = np.nanmin(along[q][..., band[q]], -1)
        save[f"row_{q}_hi"] = np.nanmax(along[q][..., band[q]], -1)
    save["row_Vp_didv"] = along["Vp"][..., -1]
    save["center_Vp_didv"] = center["Vp"][..., -1]
    save["center_ne_didv"] = center["ne"][..., -1]
    for q in ("Vp", "Te", "ne"):
        c0 = save[f"center_{q}"]
        print(f"center {q}: stat median {np.nanmedian(save[f'center_{q}_stat']):.3g}, "
              f"band median -{np.nanmedian(c0 - save[f'center_{q}_lo']):.3g} / +{np.nanmedian(save[f'center_{q}_hi'] - c0):.3g}")
    print(f"center Vp at dI/dV peak minus pipeline: median {np.nanmedian(save['center_Vp_didv'] - save['center_Vp']):+.1f} V")
    out_path = args.out_dir / f"{args.run:02d}-iv-errors.npz"
    np.savez(out_path, **save)
    print(f"saved {out_path} ({time.time()-t0:.0f} s)")
    k = args.sweep if args.sweep is not None else int(np.argmin(np.abs(r["t_mid"] - np.mean(r["burst"]))))
    figs = args.out_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    xline_figure(save, r, k, figs / f"{args.run:02d}-iv-xline-y0-sweep{k:02d}.png")


#: x-line rows: (quantity, axis label, scale to plot units)
XLINE = (("Te", "Te (eV)", 1.0), ("Vp", "Vp (V)", 1.0), ("ne", "ne (1e12 cm⁻³), interferometer-calibrated", 1e-12))
XLINE_CORE_CM = 15.0         # y-limits from |x| <= this: beyond it the low-density edge fits run away


def xline_figure(e, r, k, out):
    """Te, Vp, ne along y = 0 at sweep ``k``: one column per antenna mode.

    Points with error bars: the pipeline, ± standard error over that mode's shots.
    Grey band: the fit-choice range. Vp also shows the dI/dV-peak definition.
    """
    x = e["row_x"]
    modes = [m for m, n in enumerate(r["modes"]) if n != "all"]
    core = np.abs(x) <= XLINE_CORE_CM
    fig, ax = plt.subplots(3, len(modes), figsize=(5.3 * len(modes), 12), sharex=True, sharey="row",
                           constrained_layout=True)
    for row, (q, label, s) in enumerate(XLINE):
        lims = []
        for c, m in enumerate(modes):
            a = ax[row, c]
            lo, hi = e[f"row_{q}_lo"][:, m, k] * s, e[f"row_{q}_hi"][:, m, k] * s
            v, err = e[f"row_{q}"][:, m, k] * s, e[f"row_{q}_stat"][:, m, k] * s
            a.fill_between(x, lo, hi, color="0.85", lw=0, label="fit-choice range")
            if q == "Vp":
                d = e["row_Vp_didv"][:, m, k]
                a.plot(x, d, "--", color="C2", lw=1.2, label="Vp at dI/dV peak")
                lims.append(d[core])
            a.errorbar(x, v, yerr=err, fmt="o-", ms=3.5, color="C0" if q == "Te" else "C3" if q == "Vp" else "k",
                       capsize=2.5, lw=1.4, label="pipeline ± standard error over shots")
            lims += [lo[core], hi[core], (v - err)[core], (v + err)[core]]
            a.grid(alpha=0.3)
            if row == 0:
                a.set_title(f"mode {r['modes'][m]}")
            if row == len(XLINE) - 1:
                a.set_xlabel("x (cm)")
        lv = np.concatenate(lims)
        lo, hi = np.nanmin(lv), np.nanmax(lv)
        ax[row, 0].set_ylim(min(0, lo - 0.05 * (hi - lo)), hi + 0.08 * (hi - lo))
        ax[row, 0].set_ylabel(label)
        ax[row, 0].legend(fontsize=8, loc="lower center")
    fig.suptitle(f"Run {int(e['run'])}, P26 swept LP: y = 0 cm, sweep {k} "
                 f"({r['t_start'][k]*1e3:.2f}–{r['t_stop'][k]*1e3:.2f} ms; burst "
                 f"{r['burst'][0]*1e3:.1f}–{r['burst'][1]*1e3:.1f} ms). Grey: Te fit window 2–15 % … 10–50 %; "
                 f"Vp tangent thresholds moved; ne recalibrated for each.", fontsize=10.5)
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print("figure:", out)


if __name__ == "__main__":
    main()
