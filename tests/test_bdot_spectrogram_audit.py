"""Unit tests for dual_band_spectrogram and 2024-eRing Bdot spectrogram anomaly screening."""

import os
import sys
import unittest

import numpy as np
import pandas as pd
import pytest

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
        n_pts = 100_000
        t = np.arange(n_pts, dtype=np.float64) * dt
        sig = 0.2 * np.sin(2.0 * np.pi * 300e6 * t)
        spec = dual_band_spectrogram(sig, dt=dt, n_time_bins=10)
        above_nyq = spec.hf_freqs_hz > 1.05e9
        self.assertTrue(np.all(spec.hf_db[:, above_nyq] == -240.0))

        with self.assertRaises(ValueError):
            dual_band_spectrogram(sig, dt=-1.0, n_time_bins=10)
        with self.assertRaises(ValueError):
            dual_band_spectrogram(np.zeros(10), dt=dt, n_time_bins=10)
        with self.assertRaisesRegex(ValueError, "LF FFT spacing"):  # 1 us bins cannot fill 0.2 MHz LF bins
            dual_band_spectrogram(sig, dt=dt, n_time_bins=50)
        self.assertTrue(np.all(spec.lf_db > -240.0))

    def test_lf_band_rejects_hf_lines_and_keeps_calibration(self) -> None:
        amp = 0.5
        in_band_db = 10.0 * np.log10(amp**2 / 2.0 / 1.5)  # mean square over the Hann noise bandwidth
        for dt in (2e-10, 1e-10):
            t = np.arange(int(round(200e-6 / dt)), dtype=np.float64) * dt
            for f_mhz in (12.0, 45.0, 88.0, 160.0, 590.0):
                spec = dual_band_spectrogram(amp * np.sin(2.0 * np.pi * f_mhz * 1e6 * t), dt=dt, n_time_bins=10)
                peak_db = float(spec.lf_db.max())
                if f_mhz < 50.0:
                    self.assertAlmostEqual(peak_db, in_band_db, delta=0.1, msg=f"{f_mhz} MHz")
                else:
                    self.assertLess(peak_db, in_band_db - 60.0, msg=f"{f_mhz} MHz")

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
            ({"bdot_t0_ms": -0.0004}, "20241031__20241031_B250G500G__t0_0.0__fs_5.0", "CLEAN"),
            ({"bdot_t0_ms": 0.0004}, "20241031__20241031_B250G500G__t0_0.0__fs_5.0", "CLEAN"),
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
            "xray_status": ["GOOD_PULSES"] * 10,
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

    def test_cache_stem_names_every_non_default_setting(self) -> None:
        octnov = cache_bdot_spectrograms.SUBSET_DATES["octnov"]
        chs = ["C1", "C2", "C3"]
        for args, stem in (
            (("octnov", octnov, chs, 100), "octnov"),
            (("octnov", octnov, chs[::-1], 100), "octnov"),
            (("octnov", {"20241102"}, chs, 100), "octnov_20241102"),
            (("octnov", {"20241102", "20241101"}, chs, 100), "octnov_20241101_20241102"),
            (("octnov", octnov, ["C3"], 100), "octnov_C3"),
            (("octnov", octnov, chs, 50), "octnov_50bins"),
            (("dec", cache_bdot_spectrograms.SUBSET_DATES["dec"], ["C2", "C3"], 100), "dec"),
            (("octnov", {"20241102"}, ["C3", "C1"], 50), "octnov_20241102_C1-C3_50bins"),
        ):
            self.assertEqual(cache_bdot_spectrograms._cache_stem(*args), stem)


HF_FREQS = np.linspace(0.0, 2500.0, 129, dtype=np.float32)
LF_FREQS = (np.arange(50, dtype=np.float32) + 0.5) * 1.0


def _noise_spectrograms(n_shots: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(hf, lf, t_bins_ms)`` for one channel: 3 dB noise, 20 time bins."""
    rng = np.random.default_rng(seed)
    hf = rng.normal(-70.0, 3.0, (n_shots, 20, len(HF_FREQS))).astype(np.float32)
    lf = rng.normal(-75.0, 3.0, (n_shots, 20, len(LF_FREQS))).astype(np.float32)
    return hf, lf, np.tile(np.linspace(3.0, 13.0, 20), (n_shots, 1))


def _score(hf, lf, t_bins, flags) -> pd.DataFrame:
    df = pd.DataFrame({"shot_idx": np.arange(len(hf)), "run_key": "r", "probe_flag": flags})
    return sba.score_channel_anomalies(df, hf, lf, t_bins, HF_FREQS, LF_FREQS, "C3")


def test_rank2_residual_does_not_hide_a_strong_outlier():
    hf, lf, t_bins = _noise_spectrograms(10)
    hf[4, 5:15, 30:60] += 28.0
    rdf = _score(hf, lf, t_bins, "CLEAN")
    others = rdf["pca2_dB"].drop(4)
    assert rdf["pca2_dB"].idxmax() == 4
    assert rdf.loc[4, "pca2_dB"] > 2.0 * others.max()
    assert rdf.loc[4, "z_pca2"] > 3.0
    assert rdf["z_pca2"].drop(4).max() < 1.0


def test_clipped_shots_are_scored_but_never_used_as_a_reference():
    index = pd.DataFrame({
        "probe_flag": ["CLEAN", "CLEAN", "CLEAN", "MOVED_PROBE_X30", "CLEAN"],
        "C3_clip": [sba.CLIP_MAX_SAMPLES, sba.CLIP_MAX_SAMPLES + 1, -1, 500, -2],
    })
    flags = sba.flag_clipped(index, "C3")["probe_flag"].tolist()
    assert flags == ["CLEAN", "CLIPPED", "CLEAN", "MOVED_PROBE_X30+CLIPPED", "CLEAN"]

    hf, lf, t_bins = _noise_spectrograms(10)
    hf[7:] += 40.0
    rdf = _score(hf, lf, t_bins, ["CLEAN"] * 7 + ["CLIPPED"] * 3)
    ref = _score(hf[:7], lf[:7], t_bins[:7], "CLEAN")
    pd.testing.assert_frame_equal(rdf.iloc[:7], ref)
    assert (rdf["n_tmpl"] == 7).all()
    assert (rdf.loc[7:, "ch_max_z"] > 5.0).all()

    # A run without enough clean shots falls back to flagged ones, but not to clipped ones.
    rdf = _score(hf, lf, t_bins, ["DIST_HV_SCAN_SKIP"] * 7 + ["DIST_HV_SCAN_SKIP+CLIPPED"] * 3)
    assert (rdf["n_tmpl"] == 7).all()


def _stats_table(condition: list[str], ch_max_z: list[float], **columns) -> pd.DataFrame:
    n = len(condition)
    rng = np.random.default_rng(1)
    data = {c: rng.normal(size=n) for c in [*sba.BDOT_STAT_COLS, *sba.XRAY_STAT_COLS]}
    data.update(
        channel="C3", run_key="r", group="g", probe_flag="CLEAN", n_tmpl=n, xray_status="GOOD_PULSES",
        condition=condition, ch_max_z=ch_max_z, xray_n_pulses=np.arange(n) + 1,
    )
    return pd.DataFrame({**data, **columns})


def test_fisher_test_ignores_shots_without_data():
    nan = float("nan")
    rdf = _stats_table(["WT"] * 10 + ["BG"] * 10, [nan] * 5 + [5.0] * 4 + [1.0] + [1.0] * 10)
    wb = sba.summarize_wt_vs_bg(rdf)
    assert wb["p_fisher_z3"].iloc[0] == pytest.approx(0.0037, abs=1e-4)
    assert (wb["n_wt"] == 5).all()

    rdf.loc[5:6, "ch_max_z"] = nan  # 3 scored WT shots are too few
    wb = sba.summarize_wt_vs_bg(rdf)
    assert len(wb) == 0
    assert "3 WT and 10 BG" in sba.untested_bg_messages(rdf, wb)[0]


def test_unusable_xray_shots_are_left_out_and_reported():
    status = ["GOOD_PULSES"] * 9 + ["CLIPPED_ADC", "SATURATED_PILEUP", "SATURATED_PILEUP"]
    flags = ["CLIPPED"] + ["CLEAN"] * 11
    rdf = _stats_table(["WT"] * 12, [1.0 + 0.1 * i for i in range(12)], xray_status=status, probe_flag=flags)
    assert (sba.summarize_xray_correlations(rdf)["n"] == 8).all()
    (msg,) = sba.exclusion_messages(rdf)
    assert "1 of 12 shots clipped" in msg
    assert "3 of 11 shots left out of the X-ray correlations" in msg


def test_oct30_background_is_reported_as_untested():
    rdf = _stats_table(["BG"] * 5, [1.0] * 5, group="20241030_bg")
    (msg,) = sba.untested_bg_messages(rdf, sba.summarize_wt_vs_bg(rdf))
    assert "0 WT and 5 BG" in msg and "20241030 has no WT/BG test" in msg


def _write_cache(folder, stem: str, n_shots: int = 14) -> None:
    """Synthetic 3-channel cache with 9 WT and 5 BG shots; the last one has no data at all."""
    folder.mkdir(parents=True, exist_ok=True)
    chs = [_noise_spectrograms(n_shots, seed) for seed in range(3)]
    hf, lf = (np.stack([c[k] for c in chs], axis=1) for k in (0, 1))
    t_bins = chs[0][2]
    for a in (hf, lf, t_bins):
        a[-1] = np.nan
    np.savez(
        folder / f"bdot_spectrograms_{stem}.npz", hf_db=hf, lf_db=lf, t_bins_ms=t_bins,
        hf_freqs_mhz=HF_FREQS, lf_freqs_mhz=LF_FREQS, channel_names=np.array(["C1", "C2", "C3"]),
    )
    pd.DataFrame({
        "shot_idx": np.arange(n_shots), "date": 20241102, "group": "20241102_g", "b_field": "250G / 500G",
        "condition": ["WT"] * 9 + ["BG"] * 5, "pairing_status": "VERIFIED_BOTH", "bdot_dir": r"E:\Bdot\20241102",
        "bdot_prefix": "p", "bdot_shot": np.arange(n_shots), "bdot_t0_ms": 3.0, "bdot_fs_GHz": 5.0,
        "xray_status": "GOOD_PULSES", **{c: np.arange(n_shots) + 1.0 for c in sba.XRAY_STAT_COLS},
        **{f"{ch}_clip": 0 for ch in ("C1", "C2", "C3")},
    }).to_csv(folder / f"bdot_spectrograms_{stem}_index.csv", index=False)


def _screen(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["screen_bdot_anomalies", *argv])
    sba.main()


def test_contact_sheets_survive_a_shot_without_data(tmp_path, monkeypatch):
    monkeypatch.setattr("data_analysis.io.paths.OUTPUT_ROOT", tmp_path)
    out = tmp_path / "2024-eRing"
    _write_cache(out, "octnov")
    _screen(monkeypatch, "--channels", "C3", "--asym-pair", "C3", "C1", "--contact-sheets")
    sheets = out / "contact_sheets" / "octnov_C3"
    assert (sheets / "TOP24_C3.png").stat().st_size > 0
    assert len(list((sheets / "C3").glob("run_*.png"))) == 1
    assert len(pd.read_csv(out / "bdot_anomalies_octnov_C3.csv")) == 14


def test_tables_are_saved_before_plotting(tmp_path, monkeypatch):
    def broken_plot(*args, **kwargs):
        raise RuntimeError("plotting failed")

    monkeypatch.setattr("data_analysis.io.paths.OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(sba, "plot_contact_sheet", broken_plot)
    _write_cache(tmp_path / "2024-eRing", "octnov")
    with pytest.raises(RuntimeError, match="plotting failed"):
        _screen(monkeypatch, "--contact-sheets")
    assert (tmp_path / "2024-eRing" / "bdot_anomalies_octnov.csv").exists()
    assert (tmp_path / "2024-eRing" / "bdot_wt_vs_bg_octnov.csv").exists()


def test_partial_screenings_keep_the_full_run_tables(tmp_path, monkeypatch):
    monkeypatch.setattr("data_analysis.io.paths.OUTPUT_ROOT", tmp_path)
    out = tmp_path / "2024-eRing"
    _write_cache(out, "octnov")
    _write_cache(out, "octnov_20241102")
    _write_cache(tmp_path / "old", "octnov")

    def new_files(*argv: str) -> set[str]:
        before = {p: p.read_bytes() for p in tmp_path.rglob("*.csv")}
        _screen(monkeypatch, *argv)
        assert all(p.read_bytes() == content for p, content in before.items())
        return {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.csv") if p not in before}

    def tables(folder: str, tag: str) -> set[str]:
        return {f"{folder}/bdot_{kind}_{tag}.csv" for kind in ("anomalies", "wt_vs_bg", "xray_corr")}

    assert new_files() == tables("2024-eRing", "octnov")
    assert new_files("--channels", "C3") == tables("2024-eRing", "octnov_C3")
    assert new_files("--npz", str(out / "bdot_spectrograms_octnov_20241102.npz")) == tables(
        "2024-eRing", "octnov_20241102"
    )
    assert new_files("--npz", str(tmp_path / "old" / "bdot_spectrograms_octnov.npz")) == tables(
        "2024-eRing", "old_octnov"
    )
    assert new_files("--index-csv", str(out / "bdot_spectrograms_octnov_20241102_index.csv")) == tables(
        "2024-eRing", "octnov_index-octnov_20241102"
    )
    assert new_files("--out-csv", str(tmp_path / "mine" / "test.csv")) == {
        "mine/test.csv", "mine/bdot_wt_vs_bg_test.csv", "mine/bdot_xray_corr_test.csv"
    }


if __name__ == "__main__":
    unittest.main()
