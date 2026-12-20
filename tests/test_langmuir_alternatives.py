"""langmuir.te_semilog / vp_tangent / vp_didv and analyze_IV(details=True) on a synthetic I-V."""

import numpy as np
import pytest

from data_analysis.plasma import langmuir

TE, VP, ISAT, IE0 = 6.0, 20.0, -2e-4, 5e-3     # eV, V, A/cm^2 (ion side negative), A/cm^2 at Vp


def synthetic_iv(n=3000, seed=0):
    """Ion baseline + exponential electron current below VP, slowly rising e-sat above it."""
    V = np.linspace(-60, 60, n)
    Ie = np.where(V < VP, IE0 * np.exp((V - VP) / TE), IE0 * (1 + 0.004 * (V - VP)))
    I = ISAT + 1e-6 * V + Ie
    return V, I + np.random.default_rng(seed).normal(0, 2e-7, n)


@pytest.fixture(scope="module")
def fit():
    V, I = synthetic_iv()
    return langmuir.analyze_IV(V, I, details=True)


def test_details_keys(fit):
    f = fit[3]
    for key in ("V", "I_sub", "lower_idx", "upper_idx", "trans_voltage", "esat_volt", "I_esat", "Te_fit"):
        assert key in f
    assert 0 <= f["lower_idx"] < f["upper_idx"] <= len(f["V"])


def test_te_semilog_exact_on_exponential():
    V = np.linspace(-40, 40, 2000)
    I_sub = np.where(V < VP, IE0 * np.exp((V - VP) / TE), IE0)
    for lo, hi in ((0.02, 0.15), (0.05, 0.30), (0.10, 0.50)):
        assert langmuir.te_semilog(V, I_sub, lo, hi, Vp=VP) == pytest.approx(TE, rel=1e-6)


def test_te_semilog_ignores_ion_side_noise():
    # Noise above 2 % of max on the ion side must not enter the 2-15 % window:
    # selecting every point in range gave ~37 eV here.
    V = np.linspace(-60, 60, 3000)
    I_sub = np.where(V < VP, IE0 * np.exp((V - VP) / TE), IE0)
    I_sub = I_sub + np.random.default_rng(1).normal(0, 0.012 * IE0, V.size)
    assert langmuir.te_semilog(V, I_sub, 0.02, 0.15, Vp=VP) == pytest.approx(TE, rel=0.15)


def test_te_semilog_on_analyze_iv_curve(fit):
    # The ion baseline is fitted, not exact, so the low window drifts a little.
    Vp, _, _, f = fit
    for lo, hi in ((0.02, 0.15), (0.05, 0.30), (0.10, 0.50)):
        assert langmuir.te_semilog(f["V"], f["I_sub"], lo, hi, Vp=Vp) == pytest.approx(TE, rel=0.06)


def test_te_semilog_too_few_points(fit):
    Vp, _, _, f = fit
    assert np.isnan(langmuir.te_semilog(f["V"], f["I_sub"], 0.10, 0.1001, Vp=Vp))


def test_vp_tangent_defaults_reproduce_analyze_iv(fit):
    Vp, _, _, f = fit
    v, ie = langmuir.vp_tangent(f["V"], f["I_sub"])
    assert v == pytest.approx(Vp, abs=1e-9)
    assert ie == pytest.approx(f["I_esat"], rel=1e-9)


def test_vp_tangent_thresholds_move_vp(fit):
    _, _, _, f = fit
    vs = [langmuir.vp_tangent(f["V"], f["I_sub"], trans=t, esat=e)[0]
          for t, e in (((0.3, 0.5), 0.8), ((0.5, 0.7), 0.8), ((0.4, 0.6), 0.9))]
    assert np.all(np.isfinite(vs))
    assert np.ptp(vs) > 0.1                       # a real systematic, not a no-op
    assert all(abs(v - VP) < 3 * TE for v in vs)


def test_vp_didv_finds_knee(fit):
    _, _, _, f = fit
    v, i = langmuir.vp_didv(f["V"], f["I_sub"])
    assert VP - 3.0 < v <= VP + 0.5     # smoothing pulls the peak below a sharp kink
    assert i > 0
