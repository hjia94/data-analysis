"""Unit tests for dual_band_spectrogram and 2024-eRing Bdot spectrogram anomaly screening."""

import os
import sys
import unittest

import numpy as np
import pandas as pd

_ERING_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "experiments", "ucla-lapd", "2024-eRing")
)
if _ERING_DIR not in sys.path:
    sys.path.insert(0, _ERING_DIR)

from data_analysis.signal import DualBandSpectrogram, dual_band_spectrogram
import cache_bdot_spectrograms  # noqa: F401  (import check; needs E: to run)
import inventory_xray_bdot as ixb
import screen_bdot_anomalies as sba


class TestDualBandSpectrogramAndScreening(unittest.TestCase):
    def test_dual_band_spectrogram_hf_and_lf_tones(self) -> None:
        # 50 us total trace split into 10 bins (5 us/bin): HF nfft=1024 at 5 GS/s (204.8 ns) fits cleanly.
        n_bins = 10
        for dt, duration_s in ((2e-10, 50e-6), (1e-10, 50e-6)):
            n_pts = int(round(duration_s / dt))
            t = np.arange(n_pts, dtype=np.float64) * dt
            hf_sig = 0.4 * np.sin(2.0 * np.pi * 500e6 * t)
            lf_sig = 0.1 * np.sin(2.0 * np.pi * 12e6 * t)
            spec = dual_band_spectrogram(hf_sig + lf_sig, dt=dt, t0=0.003, n_time_bins=n_bins)

            self.assertIsInstance(spec, DualBandSpectrogram)
            self.assertEqual(spec.hf_db.shape[0], n_bins)
            self.assertEqual(spec.lf_db.shape[0], n_bins)
            self.assertAlmostEqual(float(spec.hf_freqs_hz[-1]), 2.5e9, delta=1e6)

            hf_peak_hz = float(spec.hf_freqs_hz[int(np.argmax(np.mean(spec.hf_db.astype(float), axis=0)))])
            lf_peak_hz = float(spec.lf_freqs_hz[int(np.argmax(np.mean(spec.lf_db.astype(float), axis=0)))])
            self.assertAlmostEqual(hf_peak_hz, 500e6, delta=6e6)
            self.assertAlmostEqual(lf_peak_hz, 12e6, delta=0.5e6)

            expected_rms = np.hypot(0.4, 0.1) / np.sqrt(2.0)
            self.assertAlmostEqual(float(np.median(spec.rms_v)), expected_rms, delta=0.01)

    def test_dual_band_spectrogram_sub_nyquist_padding_and_validation(self) -> None:
        dt = 5e-10  # 2 GS/s -> Nyquist = 1.0 GHz < 2.5 GHz
        n_pts = 40_000
        t = np.arange(n_pts, dtype=np.float64) * dt
        sig = 0.2 * np.sin(2.0 * np.pi * 300e6 * t)
        spec = dual_band_spectrogram(sig, dt=dt, n_time_bins=10)
        above_nyq = spec.hf_freqs_hz > 1.05e9
        self.assertTrue(np.all(spec.hf_db[:, above_nyq] == -240.0))

        with self.assertRaises(ValueError):
            dual_band_spectrogram(sig, dt=-1.0, n_time_bins=10)
        with self.assertRaises(ValueError):
            dual_band_spectrogram(np.zeros(10), dt=dt, n_time_bins=10)

    def test_score_channel_anomalies_detects_modes_and_excludes_moved_probe(self) -> None:
        n_shots, n_t, n_hf, n_lf = 8, 20, 513, 250
        hf_freqs = np.linspace(0.0, 2500.0, n_hf, dtype=np.float32)
        lf_freqs = (np.arange(n_lf, dtype=np.float32) + 0.5) * 0.2
        t_bins = np.tile(np.linspace(3.05, 12.95, n_t), (n_shots, 1))

        hf_ch = np.full((n_shots, n_t, n_hf), -70.0, dtype=np.float32)
        lf_ch = np.full((n_shots, n_t, n_lf), -75.0, dtype=np.float32)

        # Common whistler band (~450-550 MHz, t=4..10 ms) across clean shots
        m_wh = (hf_freqs >= 450.0) & (hf_freqs <= 550.0)
        m_act_t = np.arange(2, 14)
        for s in range(n_shots):
            hf_ch[s][np.ix_(m_act_t, m_wh)] = -40.0

        # Shot 4: narrowband HF outlier (+28 dB around 900 MHz at t bin 8..10)
        m_nb = (hf_freqs >= 890.0) & (hf_freqs <= 915.0)
        hf_ch[4][np.ix_([8, 9, 10], m_nb)] = -42.0

        # Shot 5: coherent LF outlier (+30 dB at ~10 MHz, with flat HF broadband)
        m_lfpk = (lf_freqs >= 9.0) & (lf_freqs <= 11.0)
        lf_ch[5][np.ix_([7, 8, 9], m_lfpk)] = -45.0

        # Shot 6: whistler quench (-30 dB dropout on active band)
        hf_ch[6][np.ix_(m_act_t, m_wh)] = -70.0

        # Shot 7: moved-probe shot with extreme global offset; must NOT corrupt clean template
        hf_ch[7][:, :] = -20.0

        # Shot 7 shares the run_key, so only its probe_flag keeps it out of the template.
        df = pd.DataFrame({
            "shot_idx": np.arange(n_shots),
            "run_key": "test_run",
            "probe_flag": ["CLEAN"] * 7 + ["MOVED_PROBE_X30"],
        })

        rdf = sba.score_channel_anomalies(df, hf_ch, lf_ch, t_bins, hf_freqs, lf_freqs, "C3")

        self.assertLess(float(rdf.loc[0, "ch_max_z"]), 1.0)
        self.assertEqual(rdf.loc[4, "ch_top_mode"], "nb_ex")
        self.assertGreater(float(rdf.loc[4, "ch_max_z"]), 5.0)
        self.assertEqual(rdf.loc[5, "ch_top_mode"], "lf_coh")
        self.assertGreater(float(rdf.loc[5, "ch_max_z"]), 5.0)
        self.assertEqual(rdf.loc[6, "ch_top_mode"], "quench")
        self.assertGreater(float(rdf.loc[6, "ch_max_z"]), 5.0)
        self.assertEqual(int(rdf.loc[0, "n_tmpl"]), 7)

    def test_shot_conditions(self) -> None:
        for date, prefix, shot, expected in (
            ("20241029", "e-ring-no-tungsten2mm-bdot", 1, "BG"),
            ("20241031", "e-ring-cal-tungsten-bdot", 4, "WT"),
            ("20241031", "e-ring-cal-tungsten-bdot", 5, "BG"),
            ("20241031", "e-ring-cal-tungsten-bdot", 34, "BG"),
            ("20241031", "e-ring-cal-tungsten-bdot", 35, "WT"),
            ("20241102", "p30-x120-bdot", 16, "BG"),
            ("20241102", "p30-x120-bdot", 21, "WT"),
            ("20241217", "e-ring-p30-kapton-bdot-cam", 5, "KAPTON"),
        ):
            rule = next(r for r in ixb.NOTION_NOTES[date] if r.match(rf"E:\Bdot\{date}", prefix, shot))
            self.assertEqual(rule.shot_condition(shot), expected, (date, prefix, shot))

    def test_run_key_and_probe_flag(self) -> None:
        base = {
            "date": 20241031, "group": "20241031_B250G500G_bg", "b_field": "250G / 500G", "condition": "BG",
            "pairing_status": "VERIFIED_BOTH", "bdot_dir": r"E:\Bdot\20241031", "bdot_prefix": "p", "bdot_shot": 0,
            "bdot_t0_ms": 2.9999, "bdot_fs_GHz": 5.0,
        }
        for changes, run_key, flag in (
            ({}, "20241031__20241031_B250G500G__t0_3.0__fs_5.0", "CLEAN"),
            ({"bdot_dir": r"E:\good_data\runA\background"}, "20241031__runA__t0_3.0__fs_5.0", "CLEAN"),
            ({"condition": "KAPTON"}, "20241031__p__250G/500G__t0_3.0__fs_5.0", "CLEAN"),
            ({"date": 20241028, "group": "g"}, "20241028__g__t0_3.0__fs_5.0", "MOVED_PROBE_X30"),
            ({"group": "g", "pairing_status": "BDOT_ONLY"}, "20241031__g__t0_3.0__fs_5.0", "MISMATCH_OR_BDOT_ONLY"),
        ):
            row = pd.Series({**base, **changes})
            self.assertEqual((sba.make_run_key(row), sba.classify_probe_flag(row)), (run_key, flag))

    def test_summary_tables(self) -> None:
        mock = pd.DataFrame({
            "channel": ["C3"] * 10,
            "run_key": ["r1"] * 10,
            "probe_flag": ["CLEAN"] * 10,
            "n_tmpl": [10] * 10,
            "condition": ["WT"] * 5 + ["BG"] * 5,
            "ch_max_z": [0.5, 1.0, 0.8, 0.6, 0.9, 0.4, 0.7, 1.1, 0.5, 0.6],
            "nb_excess_dB": np.linspace(10.0, 14.0, 10),
            "lf_coh_dB": np.linspace(5.0, 8.0, 10),
            "quench_dB": -np.linspace(2.0, 5.0, 10),
            "morph_z": np.linspace(0.5, 1.2, 10),
            "pca2_dB": np.linspace(1.0, 2.0, 10),
            "quiet_burst_dB": np.linspace(-0.5, 0.5, 10),
            "xray_n_pulses": np.arange(100, 110),
            "xray_bdot_win_pulses": np.arange(20, 30),
            "xray_area_Vs": np.linspace(1e-4, 2e-4, 10),
            "xray_area_frac_in_bdot": np.linspace(0.2, 0.6, 10),
            "xray_t_peak_ms": np.linspace(5.0, 10.0, 10),
        })
        wb = sba.summarize_wt_vs_bg(mock)
        xc = sba.summarize_xray_correlations(mock, min_n=5)
        self.assertGreater(len(wb), 0)
        self.assertIn("p_fisher_z3", wb.columns)
        self.assertGreater(len(xc), 0)
        self.assertIn("spearman_r", xc.columns)

    def test_cache_stem_prevents_partial_date_overwrite(self) -> None:
        self.assertEqual(
            cache_bdot_spectrograms._cache_stem("octnov", cache_bdot_spectrograms.SUBSET_DATES["octnov"]),
            "octnov",
        )
        self.assertEqual(
            cache_bdot_spectrograms._cache_stem("octnov", {"20241102"}),
            "octnov_20241102",
        )
        self.assertEqual(
            cache_bdot_spectrograms._cache_stem("octnov", {"20241102", "20241101"}),
            "octnov_20241101_20241102",
        )


if __name__ == "__main__":
    unittest.main()
