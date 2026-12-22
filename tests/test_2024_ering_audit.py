"""Regression tests for 2024-eRing inventory channel selection and Bdot band RMS."""

import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ERING_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "experiments", "ucla-lapd", "2024-eRing")
)
if _ERING_DIR not in sys.path:
    sys.path.insert(0, _ERING_DIR)

from data_analysis.io.LeCroy_Scope_Header import LeCroy_Scope_Header, WAVEDESC_FMT, WAVEDESC_SIZE
import check_xray_bdot_data as cxb
import inventory_xray_bdot as ixb


def _write_synthetic_trc(
    path: Path,
    samples_i16: np.ndarray,
    *,
    vgain: float = 1e-4,
    voff: float = 0.0,
    fixed_vert_gain: int = 16,
    dt: float = 1e-8,
    t0: float = -0.002,
    trig_time: tuple[int, int, int, int, int, float] = (2024, 10, 28, 15, 5, 12.345),
) -> None:
    lsh = LeCroy_Scope_Header()
    year, month, day, hour, minute, sec = trig_time
    lsh.hdr = lsh.hdr._replace(
        descriptor_name=b"WAVEDESC\0\0\0\0\0\0\0\0",
        comm_type=1,
        comm_order=1,
        wave_array_1=2 * len(samples_i16),
        wave_array_count=len(samples_i16),
        horiz_interval=dt,
        horiz_offset=t0,
        vertical_gain=vgain,
        vertical_offset=voff,
        fixed_vert_gain=fixed_vert_gain,
        min_value=-32000.0,
        max_value=31744.0,
        tt_year=year,
        tt_months=month,
        tt_days=day,
        tt_hours=hour,
        tt_minute=minute,
        tt_second=sec,
    )
    hdr_bytes = struct.pack(WAVEDESC_FMT, *lsh.hdr)
    payload_len = WAVEDESC_SIZE + 2 * len(samples_i16)
    prefix = f"#9{payload_len:09d}".encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(prefix + hdr_bytes + samples_i16.astype("<i2").tobytes())


class Test2024ERingAudit(unittest.TestCase):
    def test_oct28_xray_vdiv_reads_c4_for_shots_0_to_13(self) -> None:
        samples = np.zeros(100, dtype=np.int16)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            day_dir = root / "20241028"
            # Shot 00000: C3 is 2 V/div (idx 19), C4 is 200 mV/div (idx 16)
            _write_synthetic_trc(day_dir / "C3--E-ring-wt-Tungsten2mm-xray--00000.trc", samples, fixed_vert_gain=19)
            _write_synthetic_trc(day_dir / "C4--E-ring-wt-Tungsten2mm-xray--00000.trc", samples, fixed_vert_gain=16)
            # Shot 00013: C3 is 2 V/div (idx 19), C4 is 5 V/div (idx 20)
            _write_synthetic_trc(day_dir / "C3--E-ring-wt-Tungsten2mm-xray--00013.trc", samples, fixed_vert_gain=19)
            _write_synthetic_trc(day_dir / "C4--E-ring-wt-Tungsten2mm-xray--00013.trc", samples, fixed_vert_gain=20)
            # Shot 00014: C3 is 5 V/div (idx 20), C4 is 200 mV/div (idx 16) -> C3 is X-ray
            _write_synthetic_trc(day_dir / "C3--E-ring-wt-Tungsten2mm-xray--00014.trc", samples, fixed_vert_gain=20)
            _write_synthetic_trc(day_dir / "C4--E-ring-wt-Tungsten2mm-xray--00014.trc", samples, fixed_vert_gain=16)
            # Undated folder with Oct 28 header timestamp, shot 00005
            undated_dir = root / "good_data_run"
            _write_synthetic_trc(
                undated_dir / "C3--E-ring-wt-xray--00005.trc",
                samples,
                fixed_vert_gain=19,
                trig_time=(2024, 10, 28, 16, 13, 26.5),
            )
            _write_synthetic_trc(
                undated_dir / "C4--E-ring-wt-xray--00005.trc",
                samples,
                fixed_vert_gain=16,
                trig_time=(2024, 10, 28, 16, 13, 26.5),
            )

            recs = {(r.directory, r.shot_num): r for r in ixb._collect_trc_shots(str(root), is_xray=True)}

            r0 = recs[(str(day_dir), "00000")]
            self.assertEqual(ixb._xray_signal_channel(r0), "C4")
            self.assertEqual(r0.vdiv, "200 mV per div")

            r13 = recs[(str(day_dir), "00013")]
            self.assertEqual(ixb._xray_signal_channel(r13), "C4")
            self.assertEqual(r13.vdiv, "5 V per div")

            r14 = recs[(str(day_dir), "00014")]
            self.assertEqual(ixb._xray_signal_channel(r14), "C3")
            self.assertEqual(r14.vdiv, "5 V per div")

            r5 = recs[(str(undated_dir), "00005")]
            self.assertEqual(ixb._xray_signal_channel(r5), "C4")
            self.assertEqual(r5.vdiv, "200 mV per div")

    def test_bdot_band_rms_no_short_tail_dilution(self) -> None:
        dt = 1e-8  # 100 MS/s, matches Dec 19 Bdot records
        expected_rms = 1.0 / np.sqrt(2.0)

        with tempfile.TemporaryDirectory() as tmp:
            for n_samples in (200_002, 500_002):
                t = np.arange(n_samples, dtype=np.float64) * dt
                volts = np.sin(2.0 * np.pi * 10e6 * t)  # 10 MHz inside LF_BAND_HZ (1-50 MHz)
                samples_i16 = np.rint(volts / 1e-4).astype(np.int16)
                trc_path = Path(tmp) / f"C1--bdot--{n_samples:05d}.trc"
                _write_synthetic_trc(trc_path, samples_i16, vgain=1e-4, voff=0.0, dt=dt)

                rec = ixb.ShotRecord(
                    date="20241219",
                    directory=tmp,
                    prefix="bdot",
                    shot_num="00003",
                    channels={"C1": str(trc_path)},
                    trigger_ts=0.0,
                    trigger_str="2024-12-19 17:43:56.674",
                    dt=dt,
                    t0=-0.0025,
                    n_samples=n_samples,
                    vdiv="200 mV per div",
                )
                out = cxb.analyze_bdot_shot(rec)
                self.assertAlmostEqual(out["bdot_max_rms_V"], expected_rms, delta=expected_rms * 0.01)
                self.assertAlmostEqual(out["bdot_max_lf_rms_V"], expected_rms, delta=expected_rms * 0.01)


XRAY_NAME = "C3--e-ring-wt-xray--{:05d}.trc"
BDOT_NAME = "C3--e-ring-wt-bdot--{:05d}.trc"


@pytest.fixture
def data_drive(tmp_path, monkeypatch):
    """Empty data folders in place of E:, and an output folder in place of the default one."""
    roots = {}
    for name, folder in (
        ("XRAY_ROOT", "x-ray"), ("BDOT_ROOT", "Bdot"), ("GOOD_DATA_ROOT", "good_data"),
        ("MAGNETRON_ROOT", "magnetron"), ("FASTCAM_ROOT", "fast_cam"),
    ):
        roots[name] = tmp_path / "drive" / folder
        roots[name].mkdir(parents=True)
        monkeypatch.setattr(ixb, name, str(roots[name]))
    monkeypatch.setattr("data_analysis.io.paths.OUTPUT_ROOT", tmp_path / "out")
    return roots


def _add_paired_shots(roots, day: str, n_shots: int) -> None:
    rng = np.random.default_rng(0)
    for shot in range(n_shots):
        when = (int(day[:4]), int(day[4:6]), int(day[6:]), 15, shot, 1.0)
        for root, name in ((roots["XRAY_ROOT"], XRAY_NAME), (roots["BDOT_ROOT"], BDOT_NAME)):
            samples = rng.normal(0.0, 500.0, 20_000).astype(np.int16)
            _write_synthetic_trc(root / day / name.format(shot), samples, dt=1e-6, trig_time=when)


def _run_main(monkeypatch, module, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", [module.__name__, *argv])
    module.main()


def test_partial_runs_keep_the_full_run_csvs(data_drive, tmp_path, monkeypatch):
    _add_paired_shots(data_drive, "20241101", 2)
    _add_paired_shots(data_drive, "20241102", 2)
    out = tmp_path / "out" / "2024-eRing"

    _run_main(monkeypatch, ixb)
    _run_main(monkeypatch, cxb)
    full = {p.name: p.read_bytes() for p in out.iterdir()}
    assert set(full) == {"paired_shots_inventory.csv", "xray_bdot_quality_check.csv"}

    _run_main(monkeypatch, ixb, "--dates", "20241102")
    _run_main(monkeypatch, cxb, "--dates", "20241102", "20241101", "--skip-bdot")
    _run_main(monkeypatch, cxb, "--exclude-fn-mismatch")
    assert {p.name for p in out.iterdir()} - set(full) == {
        "paired_shots_inventory_20241102.csv",
        "xray_bdot_quality_check_20241101_20241102_skip-bdot.csv",
        "xray_bdot_quality_check_no-fn-mismatch.csv",
    }
    assert {name: (out / name).read_bytes() for name in full} == full


def test_bad_traces_do_not_stop_the_audit(data_drive, tmp_path, monkeypatch, capsys):
    day = "20241102"
    _add_paired_shots(data_drive, day, 5)
    bdot, xray = data_drive["BDOT_ROOT"] / day, data_drive["XRAY_ROOT"] / day
    for path in (bdot / BDOT_NAME.format(1), xray / XRAY_NAME.format(2)):  # truncated samples
        path.write_bytes(path.read_bytes()[:20_000])
    (bdot / BDOT_NAME.format(3)).write_bytes(b"not a scope file")  # unreadable header

    monkeypatch.chdir(tmp_path)
    _run_main(monkeypatch, cxb, "--out", "results.csv")  # a bare filename must work too
    printed = capsys.readouterr().out
    assert "skipped shot with unreadable header" in printed
    assert "2/4 shots had unreadable traces" in printed

    qc = pd.read_csv("results.csv").set_index("bdot_shot")
    assert qc.index.tolist() == [0, 1, 2, 4]
    assert qc.loc[1, "bdot_status"] == "READ_ERROR" and "Truncated" in qc.loc[1, "read_error"]
    assert qc.loc[1, "xray_status"] != "READ_ERROR" and pd.notna(qc.loc[1, "xray_vbase_V"])
    assert qc.loc[2, "xray_status"] == "READ_ERROR" and qc.loc[2, "bdot_status"] != "READ_ERROR"
    assert qc.loc[[0, 4], "read_error"].isna().all()


@pytest.mark.parametrize("root", ["XRAY_ROOT", "BDOT_ROOT", "GOOD_DATA_ROOT"])
@pytest.mark.parametrize("module", [ixb, cxb])
def test_missing_drive_keeps_old_csv(data_drive, tmp_path, monkeypatch, module, root):
    old = tmp_path / "old.csv"
    old.write_text("old results")
    monkeypatch.setattr(ixb, root, str(tmp_path / "not_mounted"))
    with pytest.raises(FileNotFoundError, match="not_mounted"):
        _run_main(monkeypatch, module, "--out", str(old))
    assert old.read_text() == "old results"


@pytest.mark.parametrize("module", [ixb, cxb])
def test_empty_result_keeps_old_csv(data_drive, tmp_path, monkeypatch, module):
    old = tmp_path / "old.csv"
    old.write_text("old results")
    with pytest.raises(ValueError, match="No rows"):
        _run_main(monkeypatch, module, "--out", str(old))
    assert old.read_text() == "old results"


def test_has_magnetron_uses_header_date_in_undated_folders(data_drive):
    _add_paired_shots(data_drive, "20241101", 1)
    _add_paired_shots(data_drive, "20241102", 1)
    _write_synthetic_trc(
        data_drive["GOOD_DATA_ROOT"] / "run_without_date" / "C1--e-ring-wt--00000.trc",
        np.zeros(100, dtype=np.int16),
        trig_time=(2024, 11, 2, 15, 0, 1.0),
    )
    rows = ixb.build_inventory()["rows"]
    assert {r["date"]: r["has_magnetron"] for r in rows} == {"20241101": False, "20241102": True}


if __name__ == "__main__":
    unittest.main()
