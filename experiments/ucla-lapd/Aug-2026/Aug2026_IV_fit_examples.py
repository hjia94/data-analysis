"""Aug-2026 swept LP: what the fitter saw, at the slider figure's time-trace points.

Re-runs the ``Aug2026_IV.py`` pipeline (188 kHz boxcar, decimation, sweep windows,
shot average per antenna mode) for one sweep at the points in
``Aug2026_IV_slider.POINTS``, checks the result against the saved plane, and draws
for each mode one figure with a row per point:

- **I-V:** the current before the boxcar (against the smoothed V), the single shots and their mean (what is
  fitted), the ion-side linear baseline and its fit region.
- **Semilog:** I - baseline, the 5-30 % region and the exponential fit -> Te.
- **Knee:** the transition (40-60 %) and e-sat (> 80 %) lines; their crossing is Vp.

It also prints Te from a straight line on ln(I - baseline) over other windows
(:func:`langmuir.te_semilog`), the quick check of how much Te depends on the window.

    .venv/bin/python experiments/ucla-lapd/Aug-2026/Aug2026_IV_fit_examples.py 34 [--sweep N]

Output: ``<out-dir>/figures/<run>-lp-fit-examples-sweepNN-<mode>.png``. The default
sweep is the one nearest mid-burst.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data_analysis.io import open_lapd
from data_analysis.plasma.langmuir import analyze_IV, exponential_func, te_semilog

import Aug2026_IV as iv
from Aug2026_bdot import CH_I, OUT_DIR, run_file
from Aug2026_IV_slider import MARKERS, POINTS, nearest_position

MODES = ("A", "B", "AB")
TE_WINDOWS = ((0.05, 0.30), (0.02, 0.15), (0.10, 0.50), (0.05, 0.60))   # printed semilog checks
PAD = (150, 50)                     # points shown below / above the exponential window


def fit_point(run, shots, win, box, k, saved):
    """Per mode: the fit with its intermediates, the single shots and the raw mean (None: no shots)."""
    V, _ = run.channel(iv.CH_LP_V, shots=shots, scope_name=iv.LP_SCOPE)
    I, _ = run.channel(iv.CH_LP_I, shots=shots, scope_name=iv.LP_SCOPE)
    Ia, _ = run.channel(CH_I[0], shots=shots, scope_name="bdot_scope")
    Ib, _ = run.channel(CH_I[1], shots=shots, scope_name="bdot_scope")
    mode = iv.antenna_mode(Ia, Ib)
    a, b = win[k]
    scale = iv.I_POLARITY / (iv.RESISTOR * iv.AREA_CM2)
    Vs = iv.smooth(V, box).mean(0)[a:b:iv.DECIMATE]
    Is = (iv.smooth(I, box) * scale)[:, a:b:iv.DECIMATE]
    out = {}
    for name in MODES:
        sel = mode == name
        if not sel.any():
            out[name] = None
            continue
        Vp, Te, ne, f = analyze_IV(Vs, Is[sel].mean(0), details=True)
        if not np.allclose((Vp, Te, ne), saved(name), equal_nan=True):
            raise SystemExit(f"mode {name}: refit {(Vp, Te, ne)} differs from the saved plane {saved(name)}")
        out[name] = dict(f=f, Vp=Vp, Te=Te, Vs=Vs, shots=Is[sel], nshot=int(sel.sum()),
                         raw_V=iv.smooth(V, box).mean(0)[a:b],
                         raw_I=(np.asarray(I, float) * scale)[sel][:, a:b].mean(0))
    return out


def draw_row(ax, d, ne, tag, shot_Te, shot_Vp):
    mA = 1e3
    f = d["f"]
    V, lo, hi = f["V"], f["lower_idx"], f["upper_idx"]
    xlim = (V[max(0, lo - PAD[0])], V[-1])
    top = f["I_sub"].max() * mA

    a = ax[0]
    a.plot(d["raw_V"], d["raw_I"] * mA, color="0.75", lw=0.6, label="current before boxcar (188 kHz pickup)")
    for n, s in enumerate(d["shots"]):
        a.plot(d["Vs"], s * mA, color="C0", lw=0.5, alpha=0.35, label="single shots" if n == 0 else None)
    a.plot(V, f["I_raw"] * mA, color="C0", lw=1.8, label=f"mean of {d['nshot']} shots (fitted)")
    a.plot(V, f["I_baseline"] * mA, "--", color="C1", label="ion-side linear baseline")
    a.plot(V[:f["isat_idx"]], f["I_raw"][:f["isat_idx"]] * mA, color="C1", lw=4, alpha=0.4, label="baseline fit region")
    a.axvline(d["Vp"], color="k", lw=0.8, ls=":")
    a.set(xlabel="V (V)", ylabel="probe current (mA)", title=f"{tag}  I–V and ion baseline")

    a = ax[1]
    pos = f["I_sub"] > 0
    a.semilogy(V[pos], f["I_sub"][pos] * mA, ".", ms=2, color="C2", label="I − baseline")
    a.semilogy(f["V_fit"], f["I_fit"] * mA, ".", ms=3, color="C3", label="fit region (5–30 % of max)")
    Vext = V[max(0, lo - PAD[1]):min(len(V), hi + PAD[1])]
    a.semilogy(Vext, exponential_func(Vext, *f["popt"]) * mA, "--", color="purple", lw=2,
               label=f"exp fit, Te = {f['Te_fit']:.2f} eV")
    a.axvline(d["Vp"], color="k", lw=0.8, ls=":", label=f"Vp = {d['Vp']:.1f} V")
    a.set_ylim(top * 3e-3, top * 2)
    a.set(xlim=xlim, xlabel="V (V)", ylabel="electron current (mA)", title=f"{tag}  semilog → Te")
    a.text(0.02, 0.97, f"single shots: Te {np.nanmean(shot_Te):.2f} ± {np.nanstd(shot_Te):.2f} eV, "
           f"Vp {np.nanmean(shot_Vp):.1f} ± {np.nanstd(shot_Vp):.1f} V ({np.isfinite(shot_Te).sum()}/{len(shot_Te)} fit)",
           transform=a.transAxes, va="top", fontsize=8)

    a = ax[2]
    a.plot(V, f["I_sub"] * mA, color="C2", lw=1.5, label="I − baseline")
    a.plot(f["trans_voltage"], f["trans_current"] * mA, "o", ms=3, color="C3", label="transition pts (40–60 %)")
    a.plot(f["esat_volt"], f["esat_curr"] * mA, "o", ms=3, color="purple", label="e-sat pts (> 80 %)")
    a.plot(V, np.polyval(f["c_trans"], V) * mA, "--", color="C3")
    a.plot(V, np.polyval(f["d_esat"], V) * mA, "--", color="purple")
    a.plot(d["Vp"], np.polyval(f["d_esat"], d["Vp"]) * mA, "kx", ms=10, mew=2, label=f"Vp = {d['Vp']:.1f} V")
    a.set_ylim(-0.1 * top, 1.15 * top)
    a.set(xlim=xlim, xlabel="V (V)", ylabel="electron current (mA)", title=f"{tag}  knee → Vp;  ne = {ne/1e12:.1f}e12 cm⁻³")
    for n, A in enumerate(ax):
        A.grid(alpha=0.3)
        A.legend(fontsize=7, loc="upper left" if n == 0 else "lower right")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=int)
    ap.add_argument("--sweep", type=int, help="default: the sweep nearest mid-burst")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    r = dict(np.load(args.out_dir / f"{args.run:02d}-iv-plane.npz"))
    modes = list(r["modes"])
    k = args.sweep if args.sweep is not None else int(np.argmin(np.abs(r["t_mid"] - np.mean(r["burst"]))))
    print(f"sweep {k}: {r['t_start'][k]*1e3:.3f}-{r['t_stop'][k]*1e3:.3f} ms "
          f"(burst {r['burst'][0]*1e3:.2f}-{r['burst'][1]*1e3:.2f} ms)")

    path = run_file(args.run)
    groups, xy = iv.shot_groups(path)
    if not np.allclose(xy, r["xy"]):
        raise SystemExit("position list differs from the saved plane -- rerun Aug2026_IV.py first")
    run = open_lapd(path)
    V0, t = run.channel(iv.CH_LP_V, shots=groups[0], scope_name=iv.LP_SCOPE)
    box = int(round(1 / (iv.F_DRIVE * float(t[1] - t[0]))))
    if box != int(r["box"]):
        raise SystemExit(f"boxcar {box} differs from the saved plane's {int(r['box'])}")
    win = iv.sweep_windows(iv.smooth(V0, box).mean(0))

    data = []
    for p in POINTS:
        i = nearest_position(xy, p)[0]
        saved = lambda n, i=i: tuple(r[q][i, modes.index(n), k] for q in ("Vp", "Te", "ne_uncal"))
        data.append((i, fit_point(run, groups[i], win, box, k, saved)))

    figs = args.out_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    for name in MODES:
        m = modes.index(name)
        fig, ax = plt.subplots(len(data), 3, figsize=(15, 4.2 * len(data)), constrained_layout=True, squeeze=False)
        for row, (i, per) in enumerate(data):
            d = per[name]
            x0, y0 = xy[i] + 0.0
            if d is None:
                ax[row, 0].set_title(f"({x0:g}, {y0:g}) cm: no {name} shots")
                for A in ax[row, 1:]:
                    A.axis("off")
                continue
            sel = r["mode"][i] == name
            draw_row(ax[row], d, r["ne"][i, m, k], f"({x0:g}, {y0:g}) cm [{MARKERS[row % len(MARKERS)]}]",
                     r["shot_Te"][i, :len(sel), k][sel], r["shot_Vp"][i, :len(sel), k][sel])
            f = d["f"]
            checks = ", ".join(f"{lo*100:.0f}-{hi*100:.0f} %: {te_semilog(f['V'], f['I_sub'], lo, hi, Vp=d['Vp']):.2f}"
                               for lo, hi in TE_WINDOWS)
            print(f"  {name} ({x0:g}, {y0:g}): Vp {d['Vp']:.1f} V, Te {d['Te']:.2f} eV; semilog Te by window: {checks}")
        fig.suptitle(f"Run {args.run}, P26 swept LP, antenna mode {name}: sweep {k}, "
                     f"{r['t_start'][k]*1e3:.2f}–{r['t_stop'][k]*1e3:.2f} ms "
                     f"(burst {r['burst'][0]*1e3:.1f}–{r['burst'][1]*1e3:.1f} ms); fits on the shot-averaged current",
                     fontsize=12)
        out = figs / f"{args.run:02d}-lp-fit-examples-sweep{k:02d}-{name}.png"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print("figure:", out)


if __name__ == "__main__":
    main()
