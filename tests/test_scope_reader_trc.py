"""Tests for fast .trc header, raw, and chunk readers in scope_reader."""

import struct
import numpy as np
import pytest

from data_analysis.io.LeCroy_Scope_Header import LeCroy_Scope_Header, WAVEDESC_FMT, WAVEDESC_SIZE
from data_analysis.io.scope_reader import (
    get_trigger_time,
    read_trc_data_simplified,
    read_trc_header,
    read_trc_raw_and_header,
    read_trc_sampled_chunks,
    scale_trc_raw,
    trc_clip_mask,
)


def _write_synthetic_trc(path, samples_i16, *, vgain=0.01, voff=0.05, dt=1e-6, t0=-0.002,
                         min_val=-32000, max_val=31744, trig_time=(2024, 11, 2, 19, 5, 12.345)):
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
        min_value=float(min_val),
        max_value=float(max_val),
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
    path.write_bytes(prefix + hdr_bytes + samples_i16.astype("<i2").tobytes())


def test_read_trc_header_and_trigger_time(tmp_path):
    p = tmp_path / "C3--test--00001.trc"
    samples = np.arange(-50, 50, dtype=np.int16)
    _write_synthetic_trc(p, samples)

    hdr = read_trc_header(p)
    assert hdr.num_samples == 100
    assert np.isclose(hdr.dt, 1e-6)
    assert np.isclose(hdr.t0, -0.002)

    tt = get_trigger_time(p)
    assert tt["year"] == 2024
    assert tt["month"] == 11
    assert tt["day"] == 2
    assert tt["hour"] == 19
    assert tt["minute"] == 5
    assert np.isclose(tt["second"], 12.345)


def test_read_trc_raw_matches_simplified(tmp_path):
    p = tmp_path / "C2--test--00002.trc"
    samples = np.linspace(-1000, 1000, 200, dtype=np.int16)
    _write_synthetic_trc(p, samples, vgain=0.02, voff=0.1)

    v_ref, t_ref = read_trc_data_simplified(p)
    raw, hdr = read_trc_raw_and_header(p)
    v_new = scale_trc_raw(raw, hdr)

    assert np.allclose(v_new, v_ref)
    assert np.allclose(hdr.time_array, t_ref)


def test_read_trc_sampled_chunks_large_and_clipping(tmp_path):
    p = tmp_path / "C2--bdot--00003.trc"
    n = 1000
    samples = np.arange(n, dtype=np.int16)
    samples[10] = -32000
    samples[11] = -31999
    samples[950] = 31744
    _write_synthetic_trc(p, samples, vgain=0.01, voff=0.0, dt=2e-10, t0=0.003)

    # Short trace mode (covers full trace without overlaps)
    chunks, _, n_clipped = read_trc_sampled_chunks(p, n_chunks=16, chunk_samples=400)
    assert [len(c) for c in chunks] == [400, 400, 200]
    assert np.allclose(np.concatenate(chunks), samples * 0.01)
    assert n_clipped == 3

    # Sparsely sampled chunks mode
    chunks_s, _, n_clipped_s = read_trc_sampled_chunks(p, n_chunks=4, chunk_samples=50)
    assert [len(c) for c in chunks_s] == [50] * 4
    assert np.allclose(chunks_s[0], samples[:50] * 0.01)
    assert np.allclose(chunks_s[-1], samples[-50:] * 0.01)
    assert n_clipped_s == 3


def test_truncated_trc_raises(tmp_path):
    p = tmp_path / "C2--bdot--00005.trc"
    _write_synthetic_trc(p, np.arange(1000, dtype=np.int16))
    p.write_bytes(p.read_bytes()[:-1000])  # the second half of the samples is missing

    with pytest.raises(ValueError):
        read_trc_raw_and_header(p)
    for kwargs in ({"n_chunks": 16, "chunk_samples": 400}, {"n_chunks": 4, "chunk_samples": 50}):
        with pytest.raises(ValueError, match="Truncated"):
            read_trc_sampled_chunks(p, **kwargs)


def test_trc_clip_mask_ignores_unset_limits(tmp_path):
    p = tmp_path / "C2--test--00004.trc"
    samples = np.array([-32000, -1, 0, 1, 31744], dtype=np.int16)

    _write_synthetic_trc(p, samples)
    assert trc_clip_mask(*read_trc_raw_and_header(p)).tolist() == [True, False, False, False, True]

    _write_synthetic_trc(p, samples, min_val=0, max_val=0)
    assert not trc_clip_mask(*read_trc_raw_and_header(p)).any()
