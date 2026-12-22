#!/usr/bin/env python3
"""Pair 2024 electron-ring X-ray and Bdot shots from ``.trc`` headers; method and labels are in README.md."""

from __future__ import annotations

import argparse
import collections
import csv
import datetime
import os
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from data_analysis.io.paths import output_path
from data_analysis.io.scope_reader import read_trc_header
from data_analysis.utils import get_files_in_folder

TRC_NAME_RE = re.compile(r"^([A-Z]\d)--(.+?)(?:--|-)?(\d{5})\.trc$")
DATE_DIR_RE = re.compile(r"(2024\d{4})")
CINE_SHOT_RE = re.compile(r"_(\d{3,5})\.cine$", re.IGNORECASE)

XRAY_ROOT = r"E:\x-ray"
BDOT_ROOT = r"E:\Bdot"
GOOD_DATA_ROOT = r"E:\good_data"
MAGNETRON_ROOT = r"E:\magnetron"
FASTCAM_ROOT = r"E:\fast_cam"

# Max |clock_err_s| for a timestamp pair; well under the ~9 s LAPD repetition period.
PAIR_TOL_S = 2.5


class RunRule(NamedTuple):
    match: Callable[[str, str, int], bool]  # (directory, lowercased prefix, shot number)
    group: str
    b_field: str
    uwave: str
    plasma: str
    notes: str
    condition: str = "WT"  # tungsten target; "BG" (no target) or "KAPTON" otherwise
    bg_shots: range = range(0)  # background shots taken inside a "WT" group

    def shot_condition(self, shot_num: int) -> str:
        return "BG" if shot_num in self.bg_shots else self.condition


# Notion run notes by date. The first matching rule wins, so order matters.
NOTION_NOTES: dict[str, list[RunRule]] = {
    "20241028": [
        RunRule(lambda d, p, n: n <= 8,
                "20241028_B400G1200G_uw20t40", "400G / 1200G", "20-40 ms", "He 3kA 20ms",
                "C4=X-ray (collimator 00-06, none 07-08); Notion: all X-ray saturates"),
        RunRule(lambda d, p, n: n <= 13,
                "20241028_B250G500G_uw20t30_C4", "250G / 500G", "20-30 ms", "He 3kA 20ms",
                "C4=X-ray, no collimator; Notion: all X-ray saturates"),
        RunRule(lambda d, p, n: True,
                "20241028_B250G500G_uw20t30_C3", "250G / 500G", "20-30 ms", "He 3kA 20ms",
                "C3=X-ray (-1.2kV, 14-16 100kOhm, 17+ 5kOhm); Notion: all X-ray saturates"),
    ],
    "20241029": [
        RunRule(lambda d, p, n: "no-tungsten" in p,
                "20241029_B400G800G_bg", "400G / 800G", "20-30 ms", "He 3kA 20ms",
                "Background (no W); X-ray -1.2kV 50ohm X100 at 135cm", "BG"),
        RunRule(lambda d, p, n: True,
                "20241029_B400G800G_wt", "400G / 800G", "20-30 ms", "He 3kA 20ms",
                "With W ball; X-ray -1.2kV 50ohm X100 at 135cm"),
    ],
    "20241030": [
        RunRule(lambda d, p, n: "He3kA_B380G800G" in d,
                "20241030_good_B380G800G_P30", "380G / 800G", "17-27 ms", "He 3kA 20ms",
                "good_data P30 W drop; X-ray -1.2kV 50ohm X100 at 135cm"),
        RunRule(lambda d, p, n: "no-tungsten" in p,
                "20241030_bg", "380G / 800G or 500G / 1kG", "17-27 ms", "He 3kA 20ms",
                "Background shot", "BG"),
        RunRule(lambda d, p, n: True,
                "20241030_B500G1kG_dist_HV_scan", "500G / 1000G", "17-27 ms", "He 3kA 20ms",
                "36: 1.2kV 135cm; 37-38: 1.2kV 200cm; 39: 1.1kV 135cm; 40: 1kV 300cm"),
    ],
    "20241031": [
        RunRule(lambda d, p, n: "He3kA_B500G1kG" in d,
                "20241031_good_B500G1kG_P30", "500G / 1000G", "17-37 ms", "He 3kA 20ms",
                "good_data P30 W drop; 135cm with 2x3.2mm Cu"),
        RunRule(lambda d, p, n: "cal-tungsten" in p,
                "20241031_cal_B380G800G", "380G / 800G", "17-27 ms", "He 3kA 20ms",
                "Detector cal (00-04 wt noCu; 05-34 bg scan; 35-41 wt Cu; 42-45 wt noCu)",
                bg_shots=range(5, 35)),
        RunRule(lambda d, p, n: "p24-example" in p,
                "20241031_p24_example", "250G / 500G", "?", "He 3kA 20ms",
                "Single P24 example shot (includes M3 math trace)"),
        RunRule(lambda d, p, n: "no-tungsten" in p,
                "20241031_B250G500G_bg", "250G / 500G", "17-27 ms", "He 3kA 20ms",
                "Background 135cm with Cu", "BG"),
        RunRule(lambda d, p, n: True,
                "20241031_B250G500G_wt", "250G / 500G", "17-27 ms", "He 3kA 20ms",
                "With W ball 135cm with Cu"),
    ],
    "20241101": [
        RunRule(lambda d, p, n: "background" in d.lower(),
                "20241101_good_B250G500G_P24_bg", "250G / 500G", "17-47 ms", "He 3kA 20ms",
                "good_data P24 background (25-29)", "BG"),
        RunRule(lambda d, p, n: "He3kA_B250G500G" in d,
                "20241101_good_B250G500G_P24_wt", "250G / 500G", "17-47 ms", "He 3kA 20ms",
                "good_data P24 W drop at x=40cm (14-24)"),
        RunRule(lambda d, p, n: "p24-wt" in p,
                "20241101_P24_shield_collimator_test", "250G / 500G", "17-27 ms", "He 3kA 20ms",
                "Lead brick / collimator tests at P24 (90-135cm)"),
        RunRule(lambda d, p, n: "p24-z13-x70" in p or "p24-z5" in p,
                "20241101_P24_x70", "250G / 500G", "17-47 ms", "He 3kA 20ms",
                "P24 x=70cm (p24-z5#00000 shares exact timestamp with x70#00000)"),
        RunRule(lambda d, p, n: "p24-z13-x40" in p and n <= 5,
                "20241101_P24_x40_wrong_trig", "250G / 500G", "17-47 ms", "He 3kA 20ms",
                "Notion: 00-05 wrong trigger timing on scope (T0=17ms instead of 15ms)"),
        RunRule(lambda d, p, n: True,
                "20241101_P24_x40_bad_bdot_note", "250G / 500G", "17-47 ms", "He 3kA 20ms",
                "Notion: 06-13 Bdot data are bad / no signal?"),
    ],
    "20241102": [
        RunRule(lambda d, p, n: "He3kA_B250G500G_pl0t20_uw15t35_P30" in d and "background" in d.lower(),
                "20241102_good_B250G500G_uw15t35_P30_bg", "250G / 500G", "15-35 ms", "He 3kA 20ms",
                "good_data P30 x=200cm background (00-05)", "BG"),
        RunRule(lambda d, p, n: "He3kA_B250G500G_pl0t20_uw15t35_P30" in d,
                "20241102_good_B250G500G_uw15t35_P30_wt", "250G / 500G", "15-35 ms", "He 3kA 20ms",
                "good_data P30 x=200cm W drop (22-26)"),
        RunRule(lambda d, p, n: "He3kA_B250G500G_pl0t20_uw17t27_P30" in d and "background" in d.lower(),
                "20241102_good_B250G500G_uw17t27_P30_bg", "250G / 500G", "17-27 ms", "He 3kA 20ms",
                "good_data P30 x=200cm background (06-10)", "BG"),
        RunRule(lambda d, p, n: "He3kA_B250G500G_pl0t20_uw17t27_P30" in d,
                "20241102_good_B250G500G_uw17t27_P30_wt", "250G / 500G", "17-27 ms", "He 3kA 20ms",
                "good_data P30 x=200cm W drop (11-20)"),
        RunRule(lambda d, p, n: "p24-z13-x40" in p,
                "20241102_P24_B380G800G", "380G / 800G", "17-47 ms", "He 3kA 20ms",
                "P24 380G/800G; Notion: 30-32 Bdot didn't trigger; no bg taken"),
        RunRule(lambda d, p, n: n <= 2,
                "20241102_P30_x120_B380G800G", "380G / 800G", "17-27 ms", "He 3kA 20ms",
                "P30 380G/800G at 120cm; no bg taken"),
        RunRule(lambda d, p, n: True,
                "20241102_P30_x120_B250G500G", "250G / 500G", "17-27 ms", "He 3kA 20ms",
                "03-15 saturates high E; 16-20 bg; 21 2xCu; 22-54 P30 x=120cm",
                bg_shots=range(16, 21)),
    ],
    "20241217": [
        RunRule(lambda d, p, n: "-d15ms" in p or "-d20ms" in p or n >= 57,
                "20241217_kapton_B310G650G_filterBC", "310G / 650G", "15-45 ms", "He 4.6kA 20ms",
                "P30 Kapton + Caltech X-ray cam (filter B/C); Notion: filenames messed up", "KAPTON"),
        RunRule(lambda d, p, n: n >= 17,
                "20241217_kapton_B325G1kG_filterAB", "325G / 1000G", "15-45 ms", "He 5.0kA 20ms",
                "P30 Kapton + Caltech cam (17-29 filter A/B, 30-56 higher mag power)", "KAPTON"),
        RunRule(lambda d, p, n: True,
                "20241217_kapton_B310G650G_nofilter", "310G / 650G", "15-45 ms", "He 4.6kA 20ms",
                "P30 Kapton + Caltech cam initial 00-16; Notion: filenames messed up", "KAPTON"),
    ],
    "20241218": [
        RunRule(lambda d, p, n: n >= 203,
                "20241218_kapton_B310G650G_late_no_bdot", "310G / 650G", "15-45 ms", "He 5.0kA 20ms",
                "Pinhole cam late shots; Notion: Bdot scope full, traces not saved", "KAPTON"),
        RunRule(lambda d, p, n: True,
                "20241218_kapton_B310G650G_cam", "310G / 650G", "15-45 ms", "He 5.0kA 20ms",
                "P30 Kapton + Caltech cam (filter C, filter B, pinhole)", "KAPTON"),
    ],
    "20241219": [
        RunRule(lambda d, p, n: True,
                "20241219_kapton_RMF_Alfven", "310G / 650G?", "15-45 ms", "He 4.0kA 20ms",
                "RMF Alfven launcher (87 kHz at 35ms); Bdot 100 MS/s LF window [-1,1]ms", "KAPTON"),
    ],
}


@dataclass
class ShotRecord:
    """One scope trigger. X-ray records read metadata from ``_select_xray_channel``; others use C3, else C2, else first."""

    date: str
    directory: str
    prefix: str
    shot_num: str
    channels: dict[str, str]  # channel -> .trc path, math traces excluded
    trigger_ts: float | None  # None if the header clock is unusable
    trigger_str: str
    dt: float
    t0: float
    n_samples: int
    vdiv: str

    @property
    def t1(self) -> float:
        return self.t0 + self.n_samples * self.dt

    @property
    def t0_ms(self) -> float:
        return self.t0 * 1e3

    @property
    def t1_ms(self) -> float:
        return self.t1 * 1e3


def check_data_roots() -> None:
    """Raise if a required data folder is missing, which usually means the E: drive is not mounted."""
    missing = [root for root in (XRAY_ROOT, BDOT_ROOT, GOOD_DATA_ROOT) if not os.path.isdir(root)]
    if missing:
        raise FileNotFoundError(f"Data folders not found (is the drive mounted?): {', '.join(missing)}")


def round_or_blank(value: float | None, ndigits: int) -> float | str:
    """Rounded value, or an empty CSV cell for None/NaN."""
    return "" if value is None or np.isnan(value) else round(value, ndigits)


def _header_timestamp(hdr) -> tuple[float | None, str]:
    hh = hdr.hdr
    tstr = (
        f"{hh.tt_year:04d}-{hh.tt_months:02d}-{hh.tt_days:02d} "
        f"{hh.tt_hours:02d}:{hh.tt_minute:02d}:{hh.tt_second:06.3f}"
    )
    if hh.tt_year != 2024:
        return None, tstr
    try:
        sec_int = int(hh.tt_second)
        usec = int(round((hh.tt_second - sec_int) * 1e6))
        if usec == 1_000_000:
            sec_int += 1
            usec = 0
        dt_obj = datetime.datetime(
            hh.tt_year, hh.tt_months, hh.tt_days, hh.tt_hours, hh.tt_minute, sec_int, usec
        )
        return dt_obj.timestamp(), tstr
    except (ValueError, OverflowError):
        return None, tstr


def _infer_date(directory: str, trigger_ts: float | None, tstr: str) -> str:
    m = DATE_DIR_RE.search(directory)
    if m:
        return m.group(1)
    return "unknown" if trigger_ts is None else tstr[:10].replace("-", "")


def normalize_stem(prefix: str) -> str:
    """Normalize X-ray / Bdot prefix differences so matching stems can be compared."""
    s = prefix.lower()
    s = re.sub(r"-(xray|bdot)(?=-|$)", "", s)
    s = s.replace("cal-tungsten2mm", "cal-tungsten")
    s = re.sub(r"--+", "-", s)
    return s.strip("-")


def _iter_matches(root: str, name_re: re.Pattern) -> Iterator[tuple[str, str, re.Match]]:
    """``(directory, path, match)`` for each file under ``root`` whose name matches, in path order."""
    for path in sorted(get_files_in_folder(root)):
        directory, name = os.path.split(path)
        m = name_re.search(name)
        if m:
            yield directory, path, m


def _read_shot_record(directory: str, prefix: str, num: str, ch_map: dict[str, str], is_xray: bool) -> ShotRecord:
    """Read the header(s) of one shot; raises if the channel that carries the metadata is unreadable."""
    if is_xray:
        dm = DATE_DIR_RE.search(directory)
        rep_ch = _select_xray_channel(dm.group(1) if dm else "", num, ch_map)
    else:
        rep_ch = "C3" if "C3" in ch_map else ("C2" if "C2" in ch_map else min(ch_map))
    hdr = read_trc_header(ch_map[rep_ch])
    ts, tstr = _header_timestamp(hdr)
    date = _infer_date(directory, ts, tstr)
    if is_xray:
        actual_ch = _select_xray_channel(date, num, ch_map)
        if actual_ch != rep_ch:
            hdr = read_trc_header(ch_map[actual_ch])
            ts, tstr = _header_timestamp(hdr)
    return ShotRecord(
        date=date,
        directory=directory,
        prefix=prefix,
        shot_num=num,
        channels=ch_map,
        trigger_ts=ts,
        trigger_str=tstr,
        dt=hdr.dt,
        t0=hdr.t0,
        n_samples=hdr.num_samples,
        vdiv=hdr.vertical_gain,
    )


def _collect_trc_shots(
    root: str,
    prefix_filter: Callable[[str], bool] = lambda p: True,
    is_xray: bool = False,
) -> list[ShotRecord]:
    grouped: dict[tuple[str, str, str], dict[str, str]] = collections.defaultdict(dict)
    for dp, path, m in _iter_matches(root, TRC_NAME_RE):
        ch, pref, num = m.groups()
        if not ch.startswith("M") and prefix_filter(pref.lower()):
            grouped[(dp, pref, num)][ch] = path

    records: list[ShotRecord] = []
    for (dp, pref, num), ch_map in sorted(grouped.items()):
        # Broad catch: a corrupt header can fail anywhere in decoding, and must not stop the scan.
        try:
            records.append(_read_shot_record(dp, pref, num, ch_map, is_xray))
        except Exception as exc:
            check_data_roots()
            print(f"WARNING: skipped shot with unreadable header: {os.path.join(dp, pref)} #{num}: {exc}")
    return records


def _header_date(path: str) -> str:
    """YYYYMMDD from a trace header, or "unknown" if the header or its clock is unusable."""
    try:
        ts, tstr = _header_timestamp(read_trc_header(path))
    except Exception as exc:
        print(f"WARNING: no date from unreadable header: {path}: {exc}")
        return "unknown"
    return _infer_date("", ts, tstr)


def _collect_companion_shots() -> tuple[set[tuple[str, ...]], set[tuple[str, ...]]]:
    """``(magnetron, fastcam)`` lookup sets.

    Both hold ``(directory, shot)``; magnetron adds ``(date, stem, shot)`` with the date
    from the trace header for undated folders, fastcam adds ``(date, shot)``.
    """
    mag: set[tuple[str, ...]] = set()
    header_dates: dict[tuple[str, str, str], str] = {}  # one header read per undated shot, not per channel
    for root in (MAGNETRON_ROOT, GOOD_DATA_ROOT):
        for dp, path, m in _iter_matches(root, TRC_NAME_RE):
            _, pref, num = m.groups()
            if "xray" in pref.lower() or "bdot" in pref.lower():
                continue
            mag.add((dp, num))
            dm = DATE_DIR_RE.search(dp)
            if dm:
                date = dm.group(1)
            else:
                shot = (dp, pref, num)
                if shot not in header_dates:
                    header_dates[shot] = _header_date(path)
                date = header_dates[shot]
            if date != "unknown":  # two unknown dates are not the same day
                mag.add((date, normalize_stem(pref), num))

    cam: set[tuple[str, ...]] = set()
    for root in (FASTCAM_ROOT, GOOD_DATA_ROOT):
        for dp, path, m in _iter_matches(root, CINE_SHOT_RE):
            num = f"{int(m.group(1)):05d}"
            dm = DATE_DIR_RE.search(os.path.basename(path)) or DATE_DIR_RE.search(dp)
            if dm:
                cam.add((dm.group(1), num))
            cam.add((dp, num))

    return mag, cam


def estimate_day_clock_offset(xrays: list[ShotRecord], bdots: list[ShotRecord]) -> float | None:
    """Find true (t_bdot - t_xray) clock offset via 3-second sliding window mode.

    Avoids the ~9 s LAPD shot-repetition aliasing that breaks naive nearest-neighbor
    matching when scopes have a multi-second clock skew (e.g. +15.73 s on Dec 17)
    or a 12-hour AM/PM skew (-42886 s on Oct 28).
    """
    diffs: list[float] = []
    for x in xrays:
        if x.trigger_ts is None:
            continue
        for b in bdots:
            if b.trigger_ts is None:
                continue
            dt = b.trigger_ts - x.trigger_ts
            if abs(dt) <= 600.0 or abs(dt + 43200.0) <= 600.0 or abs(dt - 43200.0) <= 600.0:
                diffs.append(dt)

    if not diffs:
        return None

    counts = collections.Counter(int(round(d)) for d in diffs)
    best_bin = max(counts, key=lambda k: counts[k - 1] + counts[k] + counts[k + 1])
    return float(np.median([d for d in diffs if abs(d - best_bin) <= 2.5]))


def _notion_info(date: str, rec: ShotRecord) -> RunRule:
    for rule in NOTION_NOTES.get(date, []):
        if rule.match(rec.directory, rec.prefix.lower(), int(rec.shot_num)):
            return rule
    return RunRule(lambda d, p, n: True, f"{date}_{rec.prefix}", "", "", "", "")


def _stems_match(x: ShotRecord, b: ShotRecord) -> bool:
    if x.shot_num != b.shot_num:
        return False
    if x.directory == b.directory:
        return True
    return normalize_stem(x.prefix) == normalize_stem(b.prefix)


def pair_day_shots(
    xrays: list[ShotRecord],
    bdots: list[ShotRecord],
) -> tuple[list[tuple[ShotRecord | None, ShotRecord | None, str, float | None]], float | None]:
    """``(rows, dt_clock)`` for one date; rows are ``(xray, bdot, pairing_status, clock_err_s)``.

    Pairs come first, then unpaired X-ray shots, then unpaired Bdot shots.
    """
    dt_clock = estimate_day_clock_offset(xrays, bdots)

    def clock_err(x: ShotRecord, b: ShotRecord) -> float | None:
        if dt_clock is None or x.trigger_ts is None or b.trigger_ts is None:
            return None
        return (b.trigger_ts - x.trigger_ts) - dt_clock

    rows = []
    used_x: set[int] = set()
    used_b: set[int] = set()

    candidates = []
    for xi, x in enumerate(xrays):
        for bi, b in enumerate(bdots):
            err = clock_err(x, b)
            if err is not None and abs(err) <= PAIR_TOL_S:
                candidates.append((not _stems_match(x, b), abs(err), xi, bi, err))

    # Greedy 1-to-1: stem+shot matches first, then the smallest clock error.
    for stem_differs, _, xi, bi, err in sorted(candidates):
        if xi in used_x or bi in used_b:
            continue
        used_x.add(xi)
        used_b.add(bi)
        status = "MATCHED_BY_TIMESTAMP" if stem_differs else "VERIFIED_BOTH"
        rows.append((xrays[xi], bdots[bi], status, err))

    # The Bdot scope re-saved an old trigger time under new shot numbers (e.g. Oct 30
    # 37-40, Nov 1 01-03), so only the filename can pair those; their traces may be stale.
    for xi, x in enumerate(xrays):
        if xi in used_x:
            continue
        for bi, b in enumerate(bdots):
            if bi not in used_b and _stems_match(x, b):
                used_x.add(xi)
                used_b.add(bi)
                rows.append((x, b, "FILENAME_ONLY_TIME_MISMATCH", clock_err(x, b)))
                break

    rows += [(x, None, "XRAY_ONLY", None) for xi, x in enumerate(xrays) if xi not in used_x]
    rows += [(None, b, "BDOT_ONLY", None) for bi, b in enumerate(bdots) if bi not in used_b]
    return rows, dt_clock


def _select_xray_channel(date: str, shot_num: str, channels: dict[str, str]) -> str:
    """Return the X-ray detector channel (Oct 28 shots 00-13 used C4; all others C3)."""
    if date == "20241028" and int(shot_num) <= 13 and "C4" in channels:
        return "C4"
    if "C3" in channels:
        return "C3"
    if "C4" in channels:
        return "C4"
    return min(channels)


def _xray_signal_channel(x: ShotRecord) -> str:
    """Return the X-ray detector channel for ``x``."""
    return _select_xray_channel(x.date, x.shot_num, x.channels)


def dipole_channel(x: ShotRecord, xray_ch: str) -> str | None:
    """Dipole / uwave monitor on the X-ray scope: C2, or C1 while Oct 28 had the detector on C4."""
    if x.date == "20241028" and xray_ch == "C4" and "C1" in x.channels:
        return "C1"
    return "C2" if "C2" in x.channels and xray_ch != "C2" else None


def build_inventory(dates_filter: set[str] | None = None) -> dict[str, Any]:
    """Discover and pair all 2024 X-ray and Bdot shots.

    Each row holds the CSV columns plus ``condition`` and the ``_xray_rec`` / ``_bdot_rec``
    ShotRecords; columns of a missing partner are absent.
    """
    check_data_roots()
    all_xrays = (
        _collect_trc_shots(XRAY_ROOT, is_xray=True)
        + _collect_trc_shots(GOOD_DATA_ROOT, lambda p: "xray" in p, is_xray=True)
    )
    # The filter also skips E:\Bdot\20241028\E-ring-wt-Tungsten2mm#00000, a prefixless
    # copy of the same trigger as that folder's -Bdot#00000.
    all_bdots = [r for root in (BDOT_ROOT, GOOD_DATA_ROOT) for r in _collect_trc_shots(root, lambda p: "bdot" in p)]
    mag_shots, cam_shots = _collect_companion_shots()

    x_by_date: dict[str, list[ShotRecord]] = collections.defaultdict(list)
    b_by_date: dict[str, list[ShotRecord]] = collections.defaultdict(list)
    for rec in all_xrays:
        x_by_date[rec.date].append(rec)
    for rec in all_bdots:
        b_by_date[rec.date].append(rec)

    bdot_dates = sorted(d for d in b_by_date if dates_filter is None or d in dates_filter)
    xray_only_dates = {
        d: len(x_by_date[d]) for d in sorted(x_by_date) if d not in b_by_date
    }

    all_rows: list[dict[str, Any]] = []
    clock_offsets: dict[str, float | None] = {}

    for d in bdot_dates:
        day_rows, dt_clock = pair_day_shots(x_by_date[d], b_by_date[d])
        clock_offsets[d] = dt_clock

        for x, b, status, clock_err_s in day_rows:
            rec = x or b
            info = _notion_info(d, rec)
            row: dict[str, Any] = {
                "date": d,
                "group": info.group,
                "condition": info.shot_condition(int(rec.shot_num)),
                "b_field": info.b_field,
                "uwave": info.uwave,
                "plasma": info.plasma,
                "pairing_status": status,
                "dt_clock_s": round_or_blank(dt_clock, 3),
                "clock_err_s": round_or_blank(clock_err_s, 3),
                "xray_bad_ts": False,
                "has_magnetron": False,
                "has_fastcam": False,
                "notion_notes": info.notes,
                "_xray_rec": x,
                "_bdot_rec": b,
            }
            if x is not None:
                stem = normalize_stem(x.prefix)
                mag_keys = {(d, stem, x.shot_num), (x.directory, x.shot_num)}
                cam_keys = {(d, x.shot_num), (x.directory, x.shot_num)}
                row.update({
                    "xray_dir": x.directory,
                    "xray_prefix": x.prefix,
                    "xray_shot": x.shot_num,
                    "xray_ch": _xray_signal_channel(x),
                    "xray_chs_all": ",".join(sorted(x.channels)),
                    "xray_time": x.trigger_str,
                    "xray_bad_ts": x.trigger_ts is None,
                    "xray_t0_ms": round(x.t0_ms, 4),
                    "xray_t1_ms": round(x.t1_ms, 4),
                    "xray_fs_GHz": round(1e-9 / x.dt, 4) if x.dt > 0 else "",
                    "xray_vdiv": x.vdiv,
                    "has_magnetron": not mag_keys.isdisjoint(mag_shots),
                    "has_fastcam": not cam_keys.isdisjoint(cam_shots),
                })
            if b is not None:
                row.update({
                    "bdot_dir": b.directory,
                    "bdot_prefix": b.prefix,
                    "bdot_shot": b.shot_num,
                    "bdot_chs": ",".join(sorted(b.channels)),
                    "bdot_time": b.trigger_str,
                    "bdot_t0_ms": round(b.t0_ms, 4),
                    "bdot_t1_ms": round(b.t1_ms, 4),
                    "bdot_fs_GHz": round(1e-9 / b.dt, 4) if b.dt > 0 else "",
                })
            if x is not None and b is not None:
                overlap_ms = min(x.t1_ms, b.t1_ms) - max(x.t0_ms, b.t0_ms)
                row["overlap_ms"] = round(max(0.0, overlap_ms), 4)
            all_rows.append(row)

    return {
        "rows": all_rows,
        "clock_offsets": clock_offsets,
        "xray_only_dates": xray_only_dates,
        "bdot_dates": bdot_dates,
    }


CSV_FIELDS = [
    "date", "group", "b_field", "uwave", "plasma", "pairing_status",
    "dt_clock_s", "clock_err_s",
    "xray_dir", "xray_prefix", "xray_shot", "xray_ch", "xray_chs_all",
    "xray_time", "xray_bad_ts", "xray_t0_ms", "xray_t1_ms", "xray_fs_GHz", "xray_vdiv",
    "bdot_dir", "bdot_prefix", "bdot_shot", "bdot_chs",
    "bdot_time", "bdot_t0_ms", "bdot_t1_ms", "bdot_fs_GHz",
    "overlap_ms", "has_magnetron", "has_fastcam", "notion_notes",
]


def tagged_csv_name(stem: str, *tags: str) -> str:
    """``<stem>_<tag>....csv`` without the empty tags, so that a partial run keeps the full run's file."""
    return "_".join([stem, *(t for t in tags if t)]) + ".csv"


def dates_tag(dates: Iterable[str] | None) -> str:
    return "_".join(sorted(set(dates or ())))


def write_csv(rows: list[dict[str, Any]], fields: list[str], out_csv: str) -> None:
    """Keys missing from a row become blank cells; keys not in ``fields`` are dropped.

    Raises ValueError instead of replacing ``out_csv`` with an empty table.
    """
    if not rows:
        raise ValueError(f"No rows to write; {out_csv} was not changed")
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def print_inventory_summary(inv: dict[str, Any]) -> None:
    print("\n=== X-ray-only dates (NO Bdot data anywhere on E:) ===")
    for d, cnt in inv["xray_only_dates"].items():
        print(f"  {d}: {cnt} X-ray shots")

    print("\n=== Pairing summary for dates WITH Bdot data ===")
    by_date: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in inv["rows"]:
        by_date[r["date"]][r["pairing_status"]] += 1

    header = (
        f"{'Date':8s} | {'dt_clk[s]':9s} | {'VER_BOTH':8s} | {'TS_MATCH':8s} | "
        f"{'FN_MISM':7s} | {'X_ONLY':6s} | {'B_ONLY':6s}"
    )

    def print_counts(label: str, offset: str, c: collections.Counter) -> None:
        print(
            f"{label:8s} | {offset:>9s} | {c['VERIFIED_BOTH']:8d} | {c['MATCHED_BY_TIMESTAMP']:8d} | "
            f"{c['FILENAME_ONLY_TIME_MISMATCH']:7d} | {c['XRAY_ONLY']:6d} | {c['BDOT_ONLY']:6d}"
        )

    print(header)
    print("-" * len(header))
    for d in inv["bdot_dates"]:
        off = inv["clock_offsets"][d]
        print_counts(d, "n/a" if off is None else f"{off:+.2f}", by_date[d])
    print("-" * len(header))
    print_counts("TOTAL", "", sum(by_date.values(), collections.Counter()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Inventory & pair 2024 X-ray and Bdot shots.")
    parser.add_argument("--dates", nargs="*", default=None, help="Optional YYYYMMDD dates to filter")
    parser.add_argument(
        "--out",
        default=None,
        help="Output CSV path (default: paired_shots_inventory.csv, with any --dates added to the name)",
    )
    args = parser.parse_args()
    out_csv = args.out or str(
        output_path("2024-eRing", tagged_csv_name("paired_shots_inventory", dates_tag(args.dates)))
    )

    inv = build_inventory(dates_filter=set(args.dates) if args.dates else None)
    write_csv(inv["rows"], CSV_FIELDS, out_csv)
    print_inventory_summary(inv)
    print(f"\nSaved inventory CSV to: {out_csv}")


if __name__ == "__main__":
    main()
