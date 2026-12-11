"""Aug-2026 LP plane: slider page and summary figure from ``<run>-iv-plane.npz`` (Aug2026_IV.py).

The page (``slider_html``, the same renderer as the Jun-2026 sliders):
- **Slider:** scrubs the sweep time.
- **Dropdown:** picks the antenna mode (all / A / B / AB).
- **Panels:** ne, Te and Vp as heatmaps over the probe plane, plus their change from the
  last sweep before the burst (dne/ne in %, dTe, dVp).
- **Context plots:** ne, Te and Vp at the plane center versus time, with the antenna burst
  shaded. With ``<run>-iv-errors.npz`` (``Aug2026_IV_errors.py``) present, each mode shows
  its own three traces with error bars (shot-to-shot) and a band (fit choices), at one
  fixed scale per quantity so switching the mode is a direct comparison; without it,
  one plot of ne for every mode.

The figure: the "all" maps at three times (before, during, after the burst), with the
time traces per mode at the points in ``POINTS`` (the nearest recorded position to
each; marked on the maps). With the errors file, each trace carries the same error
bars (shot-to-shot) as the page, and each panel one band (fit choices) spanning all
three modes: the bands of the modes nearly coincide, and three overlapping ones hide the traces.

    .venv/bin/python experiments/ucla-lapd/Aug-2026/Aug2026_IV_slider.py 34

Output: ``<out-dir>/figures/<run>-iv-plane.html`` (+ ``-bundle.npz``) and ``<run>-iv-plane.png``.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data_analysis.viz.plot_utils import grid_frames
from data_analysis.viz.slider_html import SCHEMA_VERSION, write_slider_html

from Aug2026_bdot import OUT_DIR

FIELDS = (("ne", "1e12 cm^-3", "viridis"), ("Te", "eV", "inferno"), ("Vp", "V", "cividis"))
#: change from the last sweep before the burst: (name, source, unit, relative?)
CHANGES = (("dne/ne", "ne", "%", True), ("dTe", "Te", "eV", False), ("dVp", "Vp", "V", False))
CENTER_R_CM = 1.5            # positions within this radius of (0, 0) make the page's "center" trace
POINTS = ((0, 0), (3.5, 3.5), (5, 5))    # figure time traces, cm; the nearest recorded position is used
MARKERS = ("o", "s", "^")


def load(path):
    r = dict(np.load(path))
    r["ne"] = r["ne"] / 1e12
    t = r["t_mid"]
    r["ref"] = int(np.flatnonzero(r["t_stop"] < r["burst"][0])[-1])   # last sweep before the burst
    for name, q, _, rel in CHANGES:
        d = r[q] - r[q][..., r["ref"]][..., None]
        r[name] = 100 * d / r[q][..., r["ref"]][..., None] if rel else d
    return r


def scale(a, sym=False):
    """Fixed colour range shared by every mode and time: the 2-98 % spread, so the
    noisy fits at the low-density edge do not set it."""
    if sym:
        h = float(np.nanpercentile(np.abs(a), 96))
        return -h, h
    lo, hi = np.nanpercentile(a, [2, 98])
    return float(lo), float(hi)


def center_trace(r, q, m):
    near = np.hypot(*r["xy"].T) <= CENTER_R_CM
    return np.nanmedian(r[q][near, m], axis=0)


def nearest_position(xy, p):
    """Index of the recorded position nearest ``p``, and every position tied with it.

    On a 1 cm grid a half-integer request such as (3.5, 3.5) is equidistant from
    four positions. The tie goes to the one nearest the line through the origin
    and ``p`` (so a point on the diagonal stays on it), then to the smaller
    radius: deterministic and stated, rather than whichever came first in scan order.
    """
    p = np.asarray(p, float)
    d = np.hypot(*(xy - p).T)
    tied = np.flatnonzero(np.isclose(d, d.min()))
    u = p / (np.hypot(*p) or 1.0)
    off_line = np.abs(xy[tied, 0] * u[1] - xy[tied, 1] * u[0])
    best = tied[np.lexsort((np.hypot(*xy[tied].T), np.round(off_line, 6)))[0]]
    return int(best), tied


def edge_sweeps(r):
    """Sweeps the burst switches on or off partway through: no single plasma state."""
    b0, b1 = r["burst"]
    return np.array([(a < b0 < c) or (a < b1 < c) for a, c in zip(r["t_start"], r["t_stop"])])


#: center-trace error plots: (quantity in the errors file, label, unit, scale to page units)
ERROR_PLOTS = (("ne", "ne", "1e12 cm^-3", 1e-12), ("Te", "Te", "eV", 1.0), ("Vp", "Vp", "V", 1.0))


def error_contexts(r, err):
    """Per-mode context lists: ne, Te, Vp at the center with error bars and a band.

    One y-range per quantity across all modes (from every band and bar), so the
    dropdown compares modes at a fixed scale. Sweeps the burst switches on or off
    during are left out of the range, as in the PNG: one bad fit there would
    flatten every plot.
    """
    steady = ~edge_sweeps(r)
    t = r["t_mid"] * 1e3
    burst = r["burst"] * 1e3
    near = f"r ≤ {float(err['center_r_cm']):g} cm"
    ranges = {}
    for q, _, _, k in ERROR_PLOTS:
        v, e = err[f"center_{q}"][:, steady] * k, err[f"center_{q}_stat"][:, steady] * k
        lo = np.nanmin([np.nanmin(err[f"center_{q}_lo"][:, steady] * k), np.nanmin(v - e)])
        hi = np.nanmax([np.nanmax(err[f"center_{q}_hi"][:, steady] * k), np.nanmax(v + e)])
        pad = 0.05 * (hi - lo)
        ranges[q] = [float(lo - pad), float(hi + pad)]
    per_mode = []
    for m, name in enumerate(r["modes"]):
        blocks = []
        for q, label, unit, k in ERROR_PLOTS:
            blocks.append({
                "title": f"{label} at center ({near})",
                "x": {"label": "time", "unit": "ms", "values": t},
                "y": {"label": label, "unit": unit, "range": ranges[q]},
                "traces": [{"name": str(name),
                            "values": err[f"center_{q}"][m] * k,
                            "err": err[f"center_{q}_stat"][m] * k,
                            "lo": err[f"center_{q}_lo"][m] * k,
                            "hi": err[f"center_{q}_hi"][m] * k}],
                "span": [float(burst[0]), float(burst[1])], "span_label": "antenna burst"})
        per_mode.append(blocks)
    return per_mode


def error_notes(err):
    """Short notes on what the plots' bars and bands mean (numbers from the errors file)."""
    def med(a):
        return float(np.nanmedian(a))
    c = {q: err[f"center_{q}"] for q in ("ne", "Te", "Vp")}
    lo = {q: med(c[q] - err[f"center_{q}_lo"]) for q in c}
    hi = {q: med(err[f"center_{q}_hi"] - c[q]) for q in c}
    return [
        ("Error bars:", "shot-to-shot, about "
         f"{med(err['center_ne_stat'] / c['ne']) * 100:.1f} % in ne, {med(err['center_Te_stat']):.2f} eV in Te, "
         f"{med(err['center_Vp_stat']):.2f} V in Vp. Rough: only 3 shots per mode."),
        ("Shaded band:", f"other fit settings: Te -{lo['Te']:.0f}/+{hi['Te']:.0f} eV, Vp -{lo['Vp']:.0f}/+{hi['Vp']:.0f} V. "
         "Mostly a rounded I-V knee (wave potential, shot-to-shot jitter), so Te is an upper bound "
         "(the low fit window is closest) and true Vp lies between the band and the "
         f"steepest-slope value, ~{-med(err['center_Vp_didv'] - c['Vp']):.0f} V lower."),
        ("Trends:", "differences between modes, times and positions are much more certain than absolute values."),
    ]


def bundle(r, run, err=None):
    t = r["t_mid"] * 1e3
    modes = [str(m) for m in r["modes"]]
    counts = {m: int((r["mode"] == m).sum()) for m in ("A", "B", "AB")}
    groups = []
    err_ctx = error_contexts(r, err) if err is not None else None
    for m, name in enumerate(modes):
        fields = []
        specs = [(q, unit, cmap, scale(r[q])) for q, unit, cmap in FIELDS]
        specs += [(n, unit, "RdBu_r", scale(r[n], sym=True)) for n, _, unit, _ in CHANGES]
        for q, unit, cmap, (lo, hi) in specs:
            frames, xs, ys = grid_frames(r["xy"][:, 0], r["xy"][:, 1], r[q][:, m])
            fields.append({"name": q, "unit": unit, "cmap": cmap, "vmin": lo, "vmax": hi,
                           "frames": frames})
        label = "all shots" if name == "all" else f"{name} ({counts[name]} shots)"
        group = {"name": label, "fields": fields}
        if err is not None:
            group["context"] = err_ctx[m]
        groups.append(group)
    burst = r["burst"] * 1e3
    ctx = {"title": f"ne at the plane center (r <= {CENTER_R_CM:g} cm) vs time",
           "x": {"label": "time", "unit": "ms", "values": t},
           "y": {"label": "ne", "unit": "1e12 cm^-3"},
           "traces": [{"name": name, "values": center_trace(r, "ne", m)} for m, name in enumerate(modes)],
           "span": [float(burst[0]), float(burst[1])], "span_label": "antenna burst"}
    labels = [f"{tt:.2f} ms" + (" (burst)" if burst[0] <= tt <= burst[1] else "") for tt in t]
    edge = np.nanmax(r["cal_edge"])
    return {
        "schema": SCHEMA_VERSION,
        "title": f"Aug-2026 run {run:02d}: P26 swept LP, ne / Te / Vp over the plane vs time",
        "geometry": "plane",
        "axis": {"name": "time", "unit": "ms", "values": t, "labels": labels},
        "x": {"label": "x", "unit": "cm", "values": xs},
        "y": {"label": "y", "unit": "cm", "values": ys},
        "groups": groups,
        "group_label": "Antenna mode",
        "context": None if err is not None else ctx,
        "provenance": {
            "source": f"run {run:02d}, {len(r['xy'])} positions × {r['mode'].shape[1]} shots",
            "params": {"sweep": f"{(r['t_stop'][0]-r['t_start'][0])*1e3:.2f} ms ramp, -93 to +80 V",
                       "fit": "on each mode's shot-averaged I-V, 188 kHz pickup filtered out"},
            "notes": [
                ("Modes:", "A = south antenna, B = north, AB = both; all = every shot."),
                ("Change panels:", f"difference from the last sweep before the burst ({r['t_mid'][r['ref']]*1e3:.2f} ms)."),
                ("Grey cells:", "not scanned (y < -16 cm) or the fit failed."),
            ] + (error_notes(err) if err is not None else []) + [
                ("ne scale:", "set by the interferometer. Probably biased high: the profile is still at "
                 f"{edge*100:.0f} % of its peak at the scan edge, so plasma beyond x = ±18 cm is missed."),
            ],
        },
        "warning": None,
    }


def figure(r, run, out, points=POINTS, err=None):
    t = r["t_mid"] * 1e3
    burst = r["burst"] * 1e3
    pick = [int(np.argmin(abs(t - x))) for x in (burst[0] - 0.7, (burst[0] + burst[1]) / 2, burst[1] + 1.5)]
    loc = []
    for p in points:
        i, tied = nearest_position(r["xy"], p)
        loc.append(i)
        note = f" (tied with {', '.join(f'({x:g}, {y:g})' for x, y in r['xy'][tied] if (x, y) != tuple(r['xy'][i]))})" \
            if tied.size > 1 else ""
        print(f"time trace for ({p[0]:g}, {p[1]:g}) cm -> recorded ({r['xy'][i, 0] + 0.0:g}, {r['xy'][i, 1] + 0.0:g}) cm{note}")
    npt = len(loc)
    have_err = err is not None and "point_idx" in err and list(err["point_idx"]) == loc
    if err is not None and not have_err:
        print("errors file has no matching trace points: time traces without error bars")
    trace_modes = [m for m, name in enumerate(r["modes"]) if name != "all"]   # per-antenna traces only
    edge = edge_sweeps(r)                       # drawn hollow
    fig, ax = plt.subplots(4, 3 + npt, figsize=(5 * (3 + npt), 16), constrained_layout=True)
    for row, (q, unit, cmap) in enumerate(FIELDS[:3]):
        frames, xs, ys = grid_frames(r["xy"][:, 0], r["xy"][:, 1], r[q][:, 0])
        sel = frames[pick]
        lo, hi = np.nanpercentile(sel, [2, 98])
        ext = [xs[0] - .5, xs[-1] + .5, ys[0] - .5, ys[-1] + .5]
        for c, k in enumerate(pick):
            im = ax[row, c].imshow(frames[k], origin="lower", extent=ext, cmap=cmap, vmin=lo, vmax=hi)
            ax[row, c].set(title=f"{q} at {t[k]:.2f} ms", xlabel="x (cm)", ylabel="y (cm)")
            for j, i in enumerate(loc):
                ax[row, c].plot(*r["xy"][i], MARKERS[j % len(MARKERS)], ms=7, mfc="none", mec="w", mew=1.5)
        fig.colorbar(im, ax=ax[row, :3], label=f"{q} ({unit})", shrink=0.8)
        for j, i in enumerate(loc):
            a = ax[row, 3 + j]
            x0, y0 = r["xy"][i] + 0.0                              # +0.0: no "-0" in labels
            if have_err:
                k = 1e-12 if q == "ne" else 1.0
                a.fill_between(t, np.nanmin(err[f"point_{q}_lo"][j, trace_modes], 0) * k,
                               np.nanmax(err[f"point_{q}_hi"][j, trace_modes], 0) * k,
                               color="#8fa9c9", alpha=0.35, lw=0, zorder=1, label="fit-choice band")
            for m in trace_modes:
                col = f"C{m}"
                if have_err:
                    a.errorbar(t, r[q][i, m], yerr=err[f"point_{q}_stat"][j, m] * k, fmt="o-", ms=3,
                               color=col, capsize=2, lw=1.2, label=str(r["modes"][m]), zorder=3)
                else:
                    a.plot(t, r[q][i, m], "o-", ms=3, color=col, label=str(r["modes"][m]))
                a.plot(t[edge], r[q][i, m, edge], "o", ms=6, mfc="w", mec=col, zorder=4)
            a.axvspan(*burst, color="0.85", zorder=0)
            a.set(xlabel="t (ms)", ylabel=f"{q} ({unit})",
                  title=f"{q} at ({x0:g}, {y0:g}) cm  [{MARKERS[j % len(MARKERS)]}]")
            a.legend(fontsize=8)
        # One y-range per row so the points compare directly, taken from the sweeps
        # wholly before, inside or after the burst: a sweep the burst switches on or
        # off in the middle of is no single plasma state, and its fit can be far off.
        v = [r[q][i][trace_modes][:, ~edge].ravel() for i in loc]
        if have_err:
            k = 1e-12 if q == "ne" else 1.0
            v += [err[f"point_{q}_{b}"][:, trace_modes][..., ~edge].ravel() * k for b in ("lo", "hi")]
        v = np.concatenate(v)
        lo, hi = np.nanmin(v), np.nanmax(v)
        lo, hi = lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo)
        for j, i in enumerate(loc):
            a = ax[row, 3 + j]
            a.set_ylim(lo, hi)
            seen = r[q][i][trace_modes][:, edge]
            off = np.isfinite(seen) & ((seen < lo) | (seen > hi))
            if off.any():
                a.annotate(f"off scale at {t[edge][np.any(off, 0)][0]:.1f} ms: "
                           + ", ".join(f"{r['modes'][trace_modes[k]]} {seen[k][off[k]][0]:.3g}"
                                       for k in np.flatnonzero(off.any(1))),
                           (0.02, 0.03), xycoords="axes fraction", fontsize=8, color="0.3")
    # radial profiles of the "all" fit, azimuthally binned, at every 2nd sweep
    rr = np.hypot(*r["xy"].T)
    bins = np.arange(0, 19, 1.0)
    idx = np.digitize(rr, bins)
    cm = plt.get_cmap("viridis")
    for c, (q, unit, _) in enumerate(FIELDS[:3]):
        a = ax[3, c]
        for k in range(0, len(t), 2):
            prof = [np.nanmedian(r[q][idx == i, 0, k]) if (idx == i).any() else np.nan for i in range(1, len(bins))]
            a.plot(bins[:-1] + .5, prof, color=cm(k / len(t)), lw=1.5 if burst[0] <= t[k] <= burst[1] else .8,
                   ls="-" if burst[0] <= t[k] <= burst[1] else "--")
        a.set(xlabel="r (cm)", ylabel=f"{q} ({unit})", title=f"{q}(r), all shots; solid = burst")
    sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(t[0], t[-1]))
    fig.colorbar(sm, ax=ax[3, :3], label="t (ms)", shrink=0.8)
    a = ax[3, 3]
    a.plot(t, r["cal_factor"] * r["area_cm2"], "o-")
    a.set(xlabel="t (ms)", ylabel="factor", title="ne calibration factor (interferometer / probe)")
    for a in ax[3, 4:]:
        a.axis("off")
    fig.suptitle(f"Aug-2026 run {run:02d}: P26 swept LP. Maps and r-profiles: all shots. Burst {burst[0]:.1f}-{burst[1]:.1f} ms "
                 "shaded; hollow markers: sweeps the burst switches on/off during"
                 + ("\nTime traces: error bars = standard error over shots; blue band = fit-choice systematic, all modes "
                    "(Te window, Vp tangent thresholds; ne recalibrated for each)" if have_err else ""))
    fig.savefig(out, dpi=70)
    print("figure:", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=int)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    r = load(args.out_dir / f"{args.run:02d}-iv-plane.npz")
    figs = args.out_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    err_path = args.out_dir / f"{args.run:02d}-iv-errors.npz"
    err = dict(np.load(err_path)) if err_path.exists() else None
    if err is None:
        print(f"no {err_path.name}: context plots without error bars (run Aug2026_IV_errors.py)")
    else:
        for m in range(len(r["modes"])):       # the errors file must describe this very plane
            if not np.allclose(err["center_ne"][m] * 1e-12, center_trace(r, "ne", m), equal_nan=True):
                raise SystemExit(f"{err_path.name} does not match the plane -- rerun Aug2026_IV_errors.py")
    figure(r, args.run, figs / f"{args.run:02d}-iv-plane.png", err=err)
    write_slider_html(bundle(r, args.run, err), figs / f"{args.run:02d}-iv-plane.html")


if __name__ == "__main__":
    main()
