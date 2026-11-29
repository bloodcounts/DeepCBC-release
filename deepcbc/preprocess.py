# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""Convert Sysmex XN raw exports into the HDF5 sample store read by DeepCBC.

Input: an export folder containing

* ``SCT/`` -- one event-list CSV per sample and flow channel (columns such as
  ``FSC``, ``SSC``, ``SFL``, ``FSClog``, ``SFLx2``), named either
  ``WDF_[...][...][YYYYMMDD_HHMMSS][SampleNo]....csv`` or
  ``wdf_..._YYYYMMDD_HHMMSS_SampleNo....csv``; files with a ``(1)`` / ``_1_``
  suffix are further parts of the same measurement and are concatenated;
* ``OutputData.csv`` -- one row per measurement with ``Sample No.``,
  ``AnalyzeDate``, ``AnalyzeTime`` and the impedance histograms
  ``PLT_RAW_*`` / ``RBC_RAW_*``.

Output, per measurement: ``<out>/YYYY/MM/DD/<YYYYMMDD_HHMMSS>_<SampleNo>/data.h5``
with one dataset per view (float16), and ``<out>/samples.csv`` listing every
written sample with its ``analyser_datetime``.

Each 2D view is a 128 x 128 histogram of the events over [0, 255] in both axes,
divided by a channel scale (25 for WDF, WNR and PLT-F; 750 for RET FSC-SFLx2 and
2500 for RET FSClog-SFL), log-transformed as ``(log(h + 1e-5) + 10) / 10`` and
standardised with mean 0.485 and standard deviation 0.229. The PLT and RBC
impedance histograms (128 bins) are divided by 190 and 4500.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd

GRID_SIZE = 128
VALUE_RANGE = (0.0, 255.0)
LOG_MEAN, LOG_STD = 0.485, 0.229
PLT_RAW_SCALE, RBC_RAW_SCALE = 190.0, 4500.0

# channel -> (count scale, [(x column, y column, view name, extra divisor)])
VIEWS: Dict[str, Tuple[float, List[Tuple[str, str, str, float]]]] = {
    "WDF": (25.0, [("FSC", "SSC", "wdf_fsc_ssc", 1.0), ("FSC", "SFL", "wdf_fsc_sfl", 1.0),
                   ("SSC", "SFL", "wdf_ssc_sfl", 1.0)]),
    "WNR": (25.0, [("FSC", "SSC", "wnr_fsc_ssc", 1.0), ("FSC", "SFL", "wnr_fsc_sfl", 1.0),
                   ("SSC", "SFL", "wnr_ssc_sfl", 1.0)]),
    "PLTF": (25.0, [("FSC", "SSC", "pltf_fsc_ssc", 1.0), ("FSC", "SFL", "pltf_fsc_sfl", 1.0),
                    ("SSC", "SFL", "pltf_ssc_sfl", 1.0)]),
    # RET: overall scale 750; the log-FSC view is scaled by a further 2500 / 750
    "RET": (750.0, [("FSC", "SFLx2", "ret_fsc_sflx2", 1.0), ("FSClog", "SFL", "ret_fsclog_sfl", 2500.0 / 750.0)]),
}
COLUMN_NAMES = {"FSC": "FSC", "SSC": "SSC", "SFL": "SFL", "FSCLOG": "FSClog", "SFLX2": "SFLx2"}

_BRACKETS = re.compile(r"\[(\d{8}_\d{6})\]\[(.*?)\]")
_UNDERSCORE_DT = re.compile(r"_(\d{8})_(\d{6})_")
_DATE_FORMATS = ["%Y/%m/%d", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y%m%d", "%d/%b/%Y", "%m-%d-%Y", "%d-%m-%Y"]
_TIME_FORMATS = ["%H:%M:%S", "%H:%M", "%I:%M:%S %p", "%I:%M %p"]


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------
def density_view(x: np.ndarray, y: np.ndarray, scale: float, extra_divisor: float = 1.0) -> np.ndarray:
    """2D event histogram -> scaled, log-transformed, standardised float32 image."""
    hist, _, _ = np.histogram2d(x, y, bins=GRID_SIZE, range=[VALUE_RANGE, VALUE_RANGE])
    hist = (hist / scale).astype(np.float32)
    if extra_divisor != 1.0:
        hist = hist / extra_divisor
    return ((np.log(hist + 1e-5) + 10) / 10 - LOG_MEAN) / LOG_STD


def read_events(paths: Iterable[Path], channel: str) -> Optional[pd.DataFrame]:
    """Read and concatenate the event CSVs of one channel (only the columns the views need)."""
    needed = {c.upper() for x, y, _, _ in VIEWS[channel][1] for c in (x, y)}
    frames = []
    for path in paths:
        df = pd.read_csv(path, usecols=lambda c: str(c).upper() in needed, engine="c", low_memory=False)
        df = df.rename(columns={c: COLUMN_NAMES[c.upper()] for c in df.columns if c.upper() in COLUMN_NAMES})
        frames.append(df.apply(pd.to_numeric, errors="coerce").astype(np.float32))
    if not frames:
        return None
    events = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    return events if len(events) else None


def channel_views(events: pd.DataFrame, channel: str) -> Tuple[Dict[str, np.ndarray], List[str]]:
    scale, views = VIEWS[channel]
    out, missing = {}, []
    lo, hi = VALUE_RANGE
    for x, y, name, extra in views:
        if x not in events.columns or y not in events.columns:
            missing.append(name)
            continue
        xs, ys = events[x].values, events[y].values
        if not ((xs >= lo) & (xs <= hi) & (ys >= lo) & (ys <= hi)).any():  # no valid event (NaN compares False)
            missing.append(name)
            continue
        out[name] = density_view(xs, ys, scale, extra)
    return out, missing


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------
def parse_sct_filename(name: str) -> Optional[Tuple[str, str, str]]:
    """Return ``(channel, 'YYYYMMDD_HHMMSS', sample_no)`` for a SCT export file name, else None."""
    if not name.lower().endswith(".csv"):
        return None
    channel = name.split("_", 1)[0].upper()
    if channel not in VIEWS and channel != "WPC":
        return None
    if "[" in name and "]" in name:
        m = _BRACKETS.search(name)
        return (channel, m.group(1), m.group(2).strip()) if m else None
    m = _UNDERSCORE_DT.search(name)
    if not m:
        return None
    date, time = m.groups()
    s = re.search(rf"_{date}_{time}_+([^_\.]+)", name)
    if not s:
        return None
    return channel, f"{date}_{time}", re.sub(r"\(\d+\)$", "", s.group(1))


def find_measurements(sct_dir: Path, channels: Iterable[str]) -> Dict[str, Dict[str, List[Path]]]:
    """Group SCT files as ``{'<datetime>_<sample>': {channel: [paths]}}``."""
    channels = {c.upper() for c in channels}
    found: Dict[str, Dict[str, List[Path]]] = defaultdict(lambda: defaultdict(list))
    for root, _, files in os.walk(sct_dir):
        for name in sorted(files):
            parsed = parse_sct_filename(name)
            if parsed and parsed[0] in channels:
                channel, dt, sample = parsed
                found[f"{dt}_{sample}"][channel].append(Path(root) / name)
    return found


# ---------------------------------------------------------------------------
# Impedance histograms from OutputData.csv
# ---------------------------------------------------------------------------
def _parse_datetime(date: str, time: str) -> Optional[datetime]:
    for df in _DATE_FORMATS:
        for tf in _TIME_FORMATS:
            try:
                return datetime.strptime(f"{date} {time}", f"{df} {tf}")
            except ValueError:
                continue
    return None


def _to_float(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _bin_columns(columns, prefix: str) -> List[str]:
    """``<prefix>000`` ... ``<prefix>127`` in numeric order, or [] if not exactly 128 bins."""
    cols = [c for c in columns if c.startswith(prefix) and c[len(prefix):].isdigit()]
    cols.sort(key=lambda c: int(c[len(prefix):]))
    return cols if len(cols) == GRID_SIZE else []


class OutputData:
    """The measurement table of an export, indexed by analysis time.

    By default a row matches a measurement only if its ``Sample No.`` is
    identical (after trimming spaces). ``partial_match=True`` also accepts the
    looser rules of the original pipeline (one number contained in the other,
    or the same digits), for exports whose tables format sample numbers
    differently from the event-file names; an exact match always wins.
    """

    MIN_PARTIAL_LENGTH = 4  # shortest sample number accepted for a partial match

    def __init__(self, path: Path, partial_match: bool = False):
        self.partial_match = partial_match
        df = pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)
        self.plt_cols = _bin_columns(df.columns, "PLT_RAW_")
        self.rbc_cols = _bin_columns(df.columns, "RBC_RAW_")
        for name, cols in [("PLT_RAW", self.plt_cols), ("RBC_RAW", self.rbc_cols)]:
            if not cols:
                print(f"Warning: {path} has no complete set of 128 {name}_* columns; that histogram is skipped")
        times = [_parse_datetime(d, t) for d, t in zip(df["AnalyzeDate"], df["AnalyzeTime"])]
        keep = [i for i, t in enumerate(times) if t is not None]
        self.rows = df.iloc[keep].reset_index(drop=True)
        self.times = np.array([times[i].timestamp() for i in keep])
        self.samples = self.rows["Sample No."].str.strip().tolist()

    def _score(self, sample_no: str, row_sample: str) -> int:
        level = self._sample_score(sample_no, row_sample)
        return level if (level == 10000 or self.partial_match) else 0

    @classmethod
    def _sample_score(cls, sample_no: str, row_sample: str) -> int:
        """How well two sample numbers match: exact > contained > same digits > digits contained.

        Partial matches tolerate formatting differences between the event-file
        names and the table (padding, prefixes); they are only accepted when the
        shorter number has at least ``MIN_PARTIAL_LENGTH`` characters.
        """
        if not sample_no or not row_sample:
            return 0
        if row_sample == sample_no:
            return 10000
        short = cls.MIN_PARTIAL_LENGTH
        if min(len(sample_no), len(row_sample)) >= short and (sample_no in row_sample or row_sample in sample_no):
            return 1000
        a, b = "".join(filter(str.isdigit, sample_no)), "".join(filter(str.isdigit, row_sample))
        if min(len(a), len(b)) >= short:
            if a == b:
                return 500
            if a in b or b in a:
                return 100
        return 0

    def histograms(self, sample_no: str, analysed: datetime) -> Tuple[Dict[str, np.ndarray], str]:
        """PLT and RBC histograms of the row that best matches a measurement.

        Candidates are rows analysed within one hour of the measurement. They are
        ranked by how well the sample number matches (exact, contained, same
        digits), then by closeness in time, with a bonus of up to 10 s for rows
        whose histograms are non-empty. Returns ``({'plt_raw': ..., 'rbc_raw': ...},
        match)``, where ``match`` is ``'exact'``, ``'partial'`` or ``'none'``.
        """
        t = analysed.timestamp()
        best, best_score, best_level = None, -1.0, 0
        for i in np.flatnonzero(np.abs(self.times - t) < 3600):
            level = self._score(sample_no, self.samples[i])
            if level == 0:
                continue
            row = self.rows.iloc[i]
            plt = np.array([_to_float(row[c]) for c in self.plt_cols])
            rbc = np.array([_to_float(row[c]) for c in self.rbc_cols])
            score = level + 3600 - abs(self.times[i] - t) + 5 * (plt > 0).any() + 5 * (rbc > 0).any()
            if score > best_score:
                best, best_score, best_level = (plt, rbc), score, level
        if best is None:
            return {}, "none"
        out = {}
        if self.plt_cols and np.isfinite(best[0]).all():
            out["plt_raw"] = best[0] / PLT_RAW_SCALE
        if self.rbc_cols and np.isfinite(best[1]).all():
            out["rbc_raw"] = best[1] / RBC_RAW_SCALE
        return out, "exact" if best_level == 10000 else "partial"


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------
@dataclass
class _Job:
    key: str
    files: Dict[str, List[Path]]
    target: Path
    histograms: Dict[str, np.ndarray]


def _convert(job: _Job) -> Tuple[str, List[str], List[str]]:
    views, missing = {}, []
    for channel in VIEWS:
        paths = job.files.get(channel)
        if not paths:
            missing.append(channel)
            continue
        events = read_events(paths, channel)
        if events is None:
            missing.append(channel)
            continue
        v, m = channel_views(events, channel)
        views.update(v)
        missing.extend(m)
    views.update(job.histograms)
    missing += [k for k in ("plt_raw", "rbc_raw") if k not in job.histograms]
    if not views:
        (job.target / "data.h5").unlink(missing_ok=True)  # do not keep an older file for this sample
    else:
        job.target.mkdir(parents=True, exist_ok=True)
        tmp = job.target / "data.h5.tmp"
        with h5py.File(tmp, "w") as f:
            for name, arr in views.items():
                f.create_dataset(name, data=arr.astype(np.float16), compression="gzip", compression_opts=4)
            f.attrs["folder_name"] = job.key
            f.attrs["missing_views"] = json.dumps(missing)
        tmp.replace(job.target / "data.h5")
    return job.key, sorted(views), missing


def prepare_store(export_dir: str, output_dir: str, sct_subdir: str = "SCT",
                  output_data: str = "OutputData.csv", workers: int = 1, overwrite: bool = False,
                  partial_match: bool = False) -> pd.DataFrame:
    """Convert one export folder; returns (and writes) the table of converted samples.

    ``<output_dir>/samples.csv`` is extended with the new samples; rows already
    in it (including any columns added by the user) are kept unchanged.
    """
    export, out = Path(export_dir), Path(output_dir)
    if not (export / sct_subdir).is_dir():
        raise FileNotFoundError(f"No '{sct_subdir}' folder with event CSVs in {export}")
    measurements = find_measurements(export / sct_subdir, VIEWS)
    if not measurements:
        raise ValueError(f"No WDF/WNR/PLT-F/RET event files recognised in {export / sct_subdir}")
    table_path = next((p for p in export.iterdir() if p.name.lower() == output_data.lower()), None)
    table = OutputData(table_path, partial_match=partial_match) if table_path else None
    if table is None:
        print(f"Warning: no {output_data} in {export}; PLT/RBC histograms will be missing")

    jobs, rows, matches = [], [], defaultdict(int)
    for key in sorted(measurements):
        dt_str, sample_no = key[:15], key[16:]
        analysed = datetime.strptime(dt_str, "%Y%m%d_%H%M%S")
        target = out / dt_str[:4] / dt_str[4:6] / dt_str[6:8] / key
        rows.append({"Sample No.": sample_no, "analyser_datetime": analysed.strftime("%Y-%m-%d %H:%M:%S"),
                     "folder": str(target.relative_to(out))})
        if (target / "data.h5").exists() and not overwrite:
            continue
        hist, match = table.histograms(sample_no, analysed) if table is not None else ({}, "none")
        matches[match] += 1
        jobs.append(_Job(key, dict(measurements[key]), target, hist))

    print(f"{len(measurements)} measurements in {export}; converting {len(jobs)}")
    if jobs:
        print(f"Impedance histograms: {matches['exact']} matched by exact sample number, "
              f"{matches['partial']} by partial sample number, {matches['none']} not found")
    results = {}
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for key, views, missing in pool.map(_convert, jobs, chunksize=8):
                results[key] = (views, missing)
    else:
        for job in jobs:
            key, views, missing = _convert(job)
            results[key] = (views, missing)

    samples = pd.DataFrame(rows)
    samples = samples[[(out / f / "data.h5").exists() for f in samples["folder"]]].reset_index(drop=True)
    out.mkdir(parents=True, exist_ok=True)
    index = out / "samples.csv"
    if index.exists():  # several exports can share one store; keep existing rows as they are
        old = pd.read_csv(index, dtype={"Sample No.": str})
        old = old[[(out / f / "data.h5").exists() for f in old["folder"]]] if len(old) else old
        samples = pd.concat([old, samples[~samples["folder"].isin(old["folder"])]], ignore_index=True)
    samples.to_csv(index, index=False)
    n_incomplete = sum(bool(m) for _, m in results.values())
    print(f"Wrote {len(results)} samples ({n_incomplete} with missing views); index: {index}")
    return samples
