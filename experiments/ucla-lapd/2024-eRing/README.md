# 2024 Energetic Electron Ring (`2024-eRing`)

Inventory, pairing, and signal-quality audit scripts for the 2024 energetic
electron ring campaigns on LAPD (Oct 23 – Dec 19, 2024), cross-referencing
the raw LeCroy ``.trc`` files on ``E:\`` with the Notion run logs under
*Projects / X-ray diagnostic / Electron ring experiment*.

## Files

| File | Purpose |
|------|---------|
| [inventory_xray_bdot.py](inventory_xray_bdot.py) | Scans ``E:\x-ray``, ``E:\Bdot``, and ``E:\good_data`` (plus ``E:\magnetron`` and ``E:\fast_cam`` companions), reads ``.trc`` WAVEDESC headers, pairs X-ray and Bdot shots per day, attaches Notion run metadata, and writes ``paired_shots_inventory.csv``. |
| [check_xray_bdot_data.py](check_xray_bdot_data.py) | Audits every paired X-ray + Bdot shot: checks ADC clipping, baseline/noise, discrete pulse counts vs. pile-up saturation, overlap with the Bdot acquisition window, dipole antenna monitor, and chunk-sampled Bdot RMS / whistler-band activity; writes ``xray_bdot_quality_check.csv``. |
| [cache_bdot_spectrograms.py](cache_bdot_spectrograms.py) | Single-pass 100%-contiguous dual-band Bdot spectrogram builder (reusing ``data_analysis.signal.dual_band_spectrogram`` across all ``C1``–``C3`` channels and ``5/10/20 GS/s`` sampling rates) for every Bdot shot in the inventory; saves ``bdot_spectrograms_<subset>.npz`` + ``_index.csv``. Run ``check_xray_bdot_data.py`` first: its CSV supplies the X-ray metrics. |
| [screen_bdot_anomalies.py](screen_bdot_anomalies.py) | Per-probe blind morphological spectrogram anomaly scorer (narrowband excess, coherent LF, whistler quench, template/rank-2 SVD residuals, optional cross-probe asymmetry), WT-vs-BG Fisher/MWU tests, X-ray Spearman correlations, and optional contact sheets. |

Generated CSVs are written outside the repo via
``data_analysis.io.paths.output_path("2024-eRing", ...)``.

## Pairing methodology

1. Both ``E:\x-ray`` / ``E:\Bdot`` and ``E:\good_data`` must be scanned together
   because curated datasets in ``E:\good_data`` were moved out of the date folders
   (except ``E:\good_data\kapton``, which has no Bdot data).
2. Because LAPD fires periodically every ~9 s, naive nearest-neighbor trigger
   matching aliases by multiples of 9 s when scopes have a clock skew (for example,
   +15.73 s on Dec 17). ``estimate_day_clock_offset()`` builds the full pairwise
   ``t_bdot - t_xray`` distribution per day (including the ±12 h branch for Oct 28's
   12-hour clock offset) and locks onto the 3 s sliding-window mode before doing
   greedy 1-to-1 matching within ±2.5 s.
3. Pairs are labeled:
   - ``VERIFIED_BOTH``: trigger times agree within ±2.5 s of the day clock offset
     and normalized filename stems + shot numbers match.
   - ``MATCHED_BY_TIMESTAMP``: trigger times agree within ±2.5 s even when filename
     prefixes/shot numbers differ (e.g., Dec 17–18 camera runs).
   - ``FILENAME_ONLY_TIME_MISMATCH``: normalized filename stems + shot numbers match,
     but trigger timestamps diverge (indicating a stale/duplicate scope save or
     unpaired trigger).

## Usage

```bash
.venv/Scripts/python.exe experiments/ucla-lapd/2024-eRing/inventory_xray_bdot.py
.venv/Scripts/python.exe experiments/ucla-lapd/2024-eRing/check_xray_bdot_data.py
```

Pass ``--dates 20241102 20241217`` to restrict to specific dates, or ``--skip-bdot``
to audit X-ray traces only. A partial run adds its filters to the default output name
(``xray_bdot_quality_check_20241102_20241217_skip-bdot.csv``), so it never replaces the
full run's CSV. ``--out`` overrides the name.

- The scripts stop if ``E:\x-ray``, ``E:\Bdot`` or ``E:\good_data`` is missing, and never
  replace a CSV with an empty one.
- A shot with an unreadable header is skipped with a printed warning. A shot whose traces
  fail in the audit gets status ``READ_ERROR`` and a message in ``read_error``.

### Contiguous Bdot spectrogram caching & per-probe anomaly screening

Oct 28 – Nov 2 Bdot traces have three channels (`C1 = By` at P21 `(8, 0)`, `C2 = Bx`
at P20 `(0, 0)`, `C3 = By` at P20 `(0, 0)` at `5 GS/s`), while Dec 17–18 runs have
`C2` and `C3` (`5/10/20 GS/s`). `screen_bdot_anomalies.py` scores each probe/channel
separately at fixed location and excludes moved-probe shots (Oct 28 `shot 0` at `x=30`,
Oct 30 `dist_HV_scan`) and timestamp-mismatched/unpaired shots from run templates:

```bash
.venv/Scripts/python.exe experiments/ucla-lapd/2024-eRing/cache_bdot_spectrograms.py --subset octnov
.venv/Scripts/python.exe experiments/ucla-lapd/2024-eRing/screen_bdot_anomalies.py --subset octnov --asym-pair C3 C1 --contact-sheets
```

- **Output names.** The cache adds non-default ``--dates``, ``--channels`` and
  ``--n-time-bins`` to its names (``bdot_spectrograms_octnov_20241102_C3_50bins.npz``).
  The screening names ``bdot_anomalies_<tag>.csv``, ``bdot_wt_vs_bg_<tag>.csv``,
  ``bdot_xray_corr_<tag>.csv`` and ``contact_sheets/<tag>/`` after the cache it reads and
  any ``--channels`` subset. With ``--out-csv``, all four follow that path instead.
  ``--npz`` alone reads the ``_index.csv`` next to it.
- **X-ray metrics.** The cache reads ``xray_bdot_quality_check.csv`` unless ``--qc-csv``
  names another file, and warns with a count of paired shots that have no X-ray metrics there.
- **Clipping.** A Bdot channel with more than ``CLIP_MAX_SAMPLES`` clipped samples gets
  ``probe_flag`` ``CLIPPED``. It is still scored and listed, but not used for templates,
  z-score references, WT/BG tests or X-ray correlations. X-ray shots with status
  ``CLIPPED_ADC`` or ``SATURATED_PILEUP`` are left out of the correlations. The number of
  shots removed is printed per run.
- **Rank-2 residual.** ``pca2_dB`` scores each template shot against a basis fitted without it.
- **LF band.** The LF spectrum is one FFT of each whole time bin, so time bins must be at
  least ``1/lf_bin_hz`` (5 us) long.
- **Oct 30.** This day has no WT/BG test: its background shots mix 380G/800G and 500G/1kG,
  and which shots are which is not recorded. The screening prints every run with background
  shots but no test.
