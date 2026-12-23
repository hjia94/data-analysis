"""Unit tests for data_analysis.signal onset, exponential growth, and frequency helpers."""

import unittest

import numpy as np

from data_analysis.signal import (
    MODE_GROWTH_MIN_RISE_PERIODS,
    detect_onset_time,
    dominant_frequency,
    fit_exponential_growth,
    fit_mode_growth,
    mode_band_envelope,
    mode_growth_resolution_limit,
    sliding_detrended_rms,
)

F0_HZ = 4000.0
DT_S = 1e-5


def _biased_shots(gamma, rng, *, nshot=40, sat=0.10, noise=0.001):
    """Shots with a reproducible 30 % step at t=0 (bias on), undone at 5 ms, and an ``F0_HZ``
    mode of growth rate ``gamma`` [1/s] saturating at ``sat``; onset jittered over 1.5 ms and
    phase random, as in the experiment. ``gamma=None`` leaves the mode out. -> ``(t_s, stack)``."""
    t = np.arange(-1.5e-3, 6.0e-3, DT_S)
    tau = 0.08e-3
    base = 1.0 - 0.3 * (1.0 - np.exp(-np.clip(t, 0.0, None) / tau))
    base += 0.3 * (1.0 - np.exp(-np.clip(t - 5.0e-3, 0.0, None) / tau))
    stack = np.empty((nshot, t.size))
    for k in range(nshot):
        amp = 0.0
        if gamma is not None:
            t0 = rng.uniform(1.5e-3, 3.0e-3)
            amp = np.minimum(0.01 * sat * np.exp(np.minimum(gamma * (t - t0), 50.0)), sat)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        stack[k] = base * (1.0 + amp * np.sin(2.0 * np.pi * F0_HZ * t + phase))
    return t, stack + noise * rng.standard_normal(stack.shape)


def _fit_biased_shots(t, stack):
    env = mode_band_envelope(stack, DT_S, F0_HZ)
    span = (t >= 0.4e-3) & (t <= 4.8e-3)
    return fit_mode_growth(t[span], env[:, span], F0_HZ, t_sat=3.8e-3)


class TestSignalOnsetHelpers(unittest.TestCase):
    def test_sliding_detrended_rms_ignores_linear_dc_ramp(self):
        t = np.arange(500) * 1e-5
        ramp = 1.0 + 200.0 * t
        t_env, env = sliding_detrended_rms(ramp, t, win_s=0.25e-3, step_s=0.05e-3)
        self.assertGreater(t_env.size, 50)
        np.testing.assert_allclose(env, 0.0, atol=1e-13)

        amp = 0.2
        sig = 2.0 + amp * np.sin(2 * np.pi * 4000.0 * t)
        _, env_s = sliding_detrended_rms(sig, t, win_s=0.50e-3, step_s=0.05e-3)
        _, env_2d = sliding_detrended_rms(np.vstack([sig, sig]), t, win_s=0.50e-3, step_s=0.05e-3)
        np.testing.assert_allclose(env_2d[0], env_s)
        np.testing.assert_allclose(env_2d[1], env_s)
        expected_rms = amp / (np.sqrt(2.0) * 2.0)
        self.assertAlmostEqual(float(np.median(env_s)), expected_rms, delta=0.005)
        self.assertLess(float(np.std(env_s) / np.mean(env_s)), 0.03)

    def test_detect_onset_time_sustain_and_t_min(self):
        t_env = np.arange(20) * 0.1
        s0 = np.zeros(20)
        s0[1] = 0.05
        s0[6] = 0.05
        s0[10:14] = 0.03
        s1 = np.zeros(20)
        s1[0:3] = 0.05
        onset = detect_onset_time(t_env, np.vstack([s0, s1]), threshold=0.015, t_min=0.4, sustain=2)
        self.assertAlmostEqual(onset[0], 1.0)
        self.assertTrue(np.isnan(onset[1]))

    def test_fit_exponential_growth_recovers_true_gamma(self):
        t = np.arange(0.0, 5.0e-3, 0.05e-3)
        gamma_true = 4000.0
        grow = 0.002 * np.exp(gamma_true * (t - 1.0e-3))
        env = 0.003 + 0.15 * grow / (0.15 + grow)
        fit = fit_exponential_growth(t, env, t_onset=1.2e-3, noise_floor=0.003)
        self.assertGreaterEqual(fit.n_points, 5)
        self.assertGreater(fit.r2, 0.98)

        pure_t = np.arange(0.0, 2.0e-3, 0.05e-3)
        pure_env = np.minimum(0.001 * np.exp(gamma_true * pure_t), 0.20)
        pure_fit = fit_exponential_growth(pure_t, pure_env)
        self.assertAlmostEqual(pure_fit.gamma, gamma_true, delta=1e-6)
        self.assertAlmostEqual(pure_fit.r2, 1.0, places=10)

        # A late spike 5x the saturated level moves peak-relative thresholds onto the
        # plateau; thresholds relative to the saturated level stay on the ramp.
        spiked = pure_env.copy()
        spiked[-3] = 1.0
        self.assertNotAlmostEqual(fit_exponential_growth(pure_t, spiked).gamma, gamma_true, delta=100.0)
        ref_fit = fit_exponential_growth(pure_t, spiked, ref_level=0.20)
        self.assertAlmostEqual(ref_fit.gamma, gamma_true, delta=1e-6)

    def test_mode_growth_recovers_gamma_through_bias_step(self):
        rng = np.random.default_rng(11)
        for gamma_true in (2000.0, 4000.0):
            fit = _fit_biased_shots(*_biased_shots(gamma_true, rng))
            self.assertGreater(fit.ok.mean(), 0.9)
            self.assertAlmostEqual(float(np.median(fit.gamma[fit.ok])), gamma_true, delta=0.15 * gamma_true)
            self.assertGreater(float(np.median(fit.rise_periods[fit.ok])), MODE_GROWTH_MIN_RISE_PERIODS)

    def test_mode_growth_flags_growth_faster_than_the_filter(self):
        rng = np.random.default_rng(12)
        limit = mode_growth_resolution_limit(F0_HZ)
        fit = _fit_biased_shots(*_biased_shots(2.0 * limit, rng))
        self.assertLess(float(np.median(fit.rise_periods[fit.ok])), MODE_GROWTH_MIN_RISE_PERIODS)
        self.assertGreater(float(np.median(fit.gamma[fit.ok])), limit)

    def test_mode_growth_finds_nothing_in_a_bare_bias_step(self):
        fit = _fit_biased_shots(*_biased_shots(None, np.random.default_rng(13)))
        self.assertLess(fit.ok.mean(), 0.1)

    def test_dominant_frequency_sub_bin_accuracy(self):
        dt = 1e-5
        t = np.arange(250) * dt
        f_true = 3870.0
        rng = np.random.default_rng(7)
        phases = rng.uniform(0, 2 * np.pi, size=(12, 1))
        stack = 1.0 + 0.15 * np.sin(2 * np.pi * f_true * t[None, :] + phases)
        stack += rng.normal(0, 0.005, size=stack.shape)
        res = dominant_frequency(stack, dt, fband=(1500.0, 12000.0), pad_factor=4)
        self.assertEqual(res.n_used, 12)
        self.assertAlmostEqual(res.f_peak_hz, f_true, delta=35.0)
        self.assertGreater(res.peak_snr, 100.0)
        self.assertLess(res.f_fwhm_hz, 700.0)


if __name__ == "__main__":
    unittest.main()
