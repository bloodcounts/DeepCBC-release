# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""Convert Sysmex XN raw exports into the HDF5 sample store read by DeepCBC.

Input: an export folder containing either

* ``SCT/`` -- one event-list CSV per sample and flow channel (columns such as
  ``FSC``, ``SSC``, ``SFL``, ``FSClog``, ``SFLx2``), named either
  ``WDF_[...][...][YYYYMMDD_HHMMSS][SampleNo]....csv`` or
  ``wdf_..._YYYYMMDD_HHMMSS_SampleNo....csv``; files with a ``(1)`` / ``_1_``
  suffix are further parts of the same measurement and are concatenated; or
* FCS files (``input_format="fcs"``) -- one list-mode FCS file per sample and
  flow channel, anywhere below the export folder, with the channel as the last
  bracketed field of the name (``...[WDF].fcs``, ``...[PLT-F].fcs``). Each file
  holds every event of the measurement. The sample number and analysis time
  are read from the file's keywords. RET files have no log-FSC parameter, so
  the RET log-FSC view is not written;

and, optionally, ``OutputData.csv`` -- one row per measurement with
``Sample No.``, ``AnalyzeDate``, ``AnalyzeTime`` and the impedance histograms
``PLT_RAW_*`` / ``RBC_RAW_*``. Without it the PLT and RBC histograms are not
written. Views that are not written are treated as missing by the model.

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
INPUT_FORMATS = ("sct", "fcs")

# FCS channel field -> channel; in RET FCS files SFL is the 0-511 signal (SFLx2 in the CSV
# exports) and SFL_EXT the 0-255 signal (SFL in the CSV exports)
FCS_CHANNELS = {"WDF": "WDF", "WNR": "WNR", "PLT-F": "PLTF", "PLTF": "PLTF", "RET": "RET", "WPC": "WPC"}
FCS_RET_NAMES = {"SFL": "SFLx2", "SFL_EXT": "SFL"}

_BRACKETS = re.compile(r"\[(\d{8}_\d{6})\]\[(.*?)\]")
_BRACKET_FIELDS = re.compile(r"\[([^\[\]]*)\]")
_FCS_CHANNEL = re.compile(r"\[([A-Za-z-]+)\]\.fcs$", re.IGNORECASE)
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
    """Read and concatenate the event files (CSV or FCS) of one channel (only the columns the views need)."""
    needed = {c.upper() for x, y, _, _ in VIEWS[channel][1] for c in (x, y)}
    paths = list(paths)
    if paths and all(Path(p).suffix.lower() == ".fcs" for p in paths):
        return _first_fcs_events(paths, channel, needed)
    frames = []
    for path in paths:
        df = pd.read_csv(path, usecols=lambda c: str(c).upper() in needed, engine="c", low_memory=False)
        df = df.rename(columns={c: COLUMN_NAMES[c.upper()] for c in df.columns if c.upper() in COLUMN_NAMES})
        if df.columns.duplicated().any():
            raise ValueError(f"{path} has repeated event columns {list(df.columns)}")
        frames.append(df.apply(pd.to_numeric, errors="coerce").astype(np.float32))
    if not frames:
        return None
    events = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    return events if len(events) else None


def _first_fcs_events(paths: List[Path], channel: str, needed) -> Optional[pd.DataFrame]:
    """Events of the first FCS copy that can be read and gives at least one view (copies are not combined)."""
    error = None
    for path in paths:
        try:
            df = pd.DataFrame(fcs_events(path, channel))
            df = df[[c for c in df.columns if c.upper() in needed]]
            df = df.rename(columns={c: COLUMN_NAMES[c.upper()] for c in df.columns if c.upper() in COLUMN_NAMES})
            df = df.astype(np.float32)
            if len(df) and channel_views(df, channel)[0]:
                return df
        except (OSError, ValueError, KeyError) as exc:
            error = exc
    if error is not None:
        raise error
    return None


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
# FCS files
# ---------------------------------------------------------------------------
def _fcs_offsets(header: bytes) -> Tuple[int, int, int, int]:
    """TEXT and DATA segment offsets from the 58-byte FCS header."""
    if len(header) < 58 or not header.startswith(b"FCS"):
        raise ValueError("not an FCS file")
    try:
        return tuple(int(header[o:o + 8].strip() or 0) for o in (10, 18, 26, 34))
    except ValueError as exc:
        raise ValueError(f"malformed FCS header: {exc}") from None


def _fcs_keywords(text: str) -> Dict[str, str]:
    """Parse an FCS TEXT segment.

    Keyword names never contain the delimiter, so the first delimiter after a
    name ends it. Inside a value a doubled delimiter stands for the delimiter
    itself, and an unpaired one ends the value (values may start or end with
    the delimiter).
    """
    if not text:
        raise ValueError("empty FCS TEXT segment")
    delim, parts, current, i = text[0], [], [], 1
    while i < len(text):
        if text[i] != delim:
            current.append(text[i])
            i += 1
            continue
        run = 1
        while i + run < len(text) and text[i + run] == delim:
            run += 1
        i += run
        if len(parts) % 2 == 0:  # end of a keyword name
            parts.append("".join(current))
            current, run = [], run - 1
        literal, separator = divmod(run, 2)
        current.extend(delim * literal)
        if separator:
            parts.append("".join(current))
            current = []
    if current:
        parts.append("".join(current))
    return {parts[k].strip().upper(): parts[k + 1] for k in range(0, len(parts) - 1, 2)}


def _decode_text(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")  # FCS 3.1
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _check_text_bounds(t0: int, t1: int, size: int) -> None:
    if not 58 <= t0 <= t1 < size:
        raise ValueError("FCS TEXT segment lies outside the file")


def read_fcs_keywords(path) -> Dict[str, str]:
    """Keywords (upper-case names) of an FCS file, without reading its events."""
    with open(path, "rb") as f:
        start, end, _, _ = _fcs_offsets(f.read(58))
        _check_text_bounds(start, end, os.fstat(f.fileno()).st_size)
        f.seek(start)
        return _fcs_keywords(_decode_text(f.read(end - start + 1)))


def read_fcs(path) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """Events (``{parameter name: values}``) and keywords of a list-mode FCS 2.0-3.1 file."""
    raw = Path(path).read_bytes()
    t0, t1, d0, d1 = _fcs_offsets(raw[:58])
    _check_text_bounds(t0, t1, len(raw))
    kw = _fcs_keywords(_decode_text(raw[t0:t1 + 1]))
    if d0 == 0 and d1 == 0:  # large files give the DATA offsets only as keywords
        d0, d1 = int(kw["$BEGINDATA"]), int(kw["$ENDDATA"])
    if kw.get("$MODE", "L").strip().upper() != "L":
        raise ValueError("only list-mode FCS files are supported")
    n_par, n_events = int(kw["$PAR"]), int(kw.get("$TOT", "0") or 0)
    if not 1 <= n_par <= len(kw) or n_events < 0:
        raise ValueError(f"invalid $PAR {n_par} or $TOT {n_events}")
    names = [kw.get(f"$P{i}N", f"P{i}").strip() for i in range(1, n_par + 1)]
    if len({n.upper() for n in names}) != n_par:
        raise ValueError(f"repeated parameter names {names}")
    kind = kw.get("$DATATYPE", "I").strip().upper()
    if kind == "I":
        widths = sorted({kw.get(f"$P{i}B", "").strip() for i in range(1, n_par + 1)})
        if len(widths) != 1 or widths[0] not in ("8", "16", "32", "64"):
            raise ValueError(f"unsupported integer widths {widths}")
        code, size = "u", int(widths[0]) // 8
    elif kind in ("F", "D"):
        code, size = "f", 4 if kind == "F" else 8
    else:
        raise ValueError(f"unsupported $DATATYPE {kind}")
    dtype = np.dtype(f"{_byte_order(kw.get('$BYTEORD', ''), size)}{code}{size}")
    count = n_par * n_events
    if count and not (t1 < d0 <= d1 < len(raw) and count * size <= d1 - d0 + 1):
        raise ValueError("FCS DATA segment is out of place, truncated or shorter than $TOT x $PAR values")
    data = np.frombuffer(raw, dtype=dtype, count=count, offset=d0 if count else 0).reshape(n_events, n_par)
    return {name: data[:, j] for j, name in enumerate(names)}, kw


def _byte_order(value: str, size: int) -> str:
    """numpy byte-order prefix for an FCS ``$BYTEORD`` (``1,2,3,4`` little, ``4,3,2,1`` big endian)."""
    if size == 1:
        return "|"
    order = re.sub(r"\s", "", value)
    if re.fullmatch(r"\d(,\d)+", order):
        order = [int(v) for v in order.split(",")]
        n = len(order)
        if n in (2, 4, 8) and (n >= size or n == 4):
            if order == list(range(1, n + 1)):
                return "<"
            if order == list(range(n, 0, -1)):
                return ">"
    raise ValueError(f"unsupported $BYTEORD {value!r}")


def fcs_events(path, channel: str) -> Dict[str, np.ndarray]:
    """Events of a Sysmex FCS file, with RET parameters named as in the CSV exports."""
    events, _ = read_fcs(path)
    if channel == "RET" and any(n.upper() == "SFL_EXT" for n in events):
        renamed = {FCS_RET_NAMES.get(n.upper(), n): v for n, v in events.items()}
        if len(renamed) != len(events):
            raise ValueError(f"RET parameters {list(events)} collide after renaming")
        events = renamed
    return events


def fcs_channel(name: str) -> Optional[str]:
    """Channel of an FCS file from its name (``...[WDF].fcs`` or ``WDF_....fcs``); None if unknown or ambiguous."""
    m = _FCS_CHANNEL.search(name)
    suffix = FCS_CHANNELS.get(m.group(1).upper()) if m else None
    prefix = FCS_CHANNELS.get(name.split("_", 1)[0].upper()) if "_" in name else None
    if suffix and prefix and suffix != prefix:
        return None
    return suffix or prefix


def safe_sample_no(sample: str) -> Optional[str]:
    """The trimmed sample number if it can be part of a folder name, else None."""
    sample = (sample or "").strip()
    return sample if sample and not any(c in sample for c in "/\\\0") else None


def _fcs_datetime(token: str) -> Optional[str]:
    """``YYYYMMDD_HHMMSS`` or ``DDMMYYYY_HHMMSS`` -> ``YYYYMMDD_HHMMSS``."""
    for fmt in ("%Y%m%d_%H%M%S", "%d%m%Y_%H%M%S"):
        try:
            t = datetime.strptime(token, fmt)
        except ValueError:
            continue
        if 1990 <= t.year <= 2100:
            return t.strftime("%Y%m%d_%H%M%S")
    return None


def fcs_measurement(name: str, keywords: Dict[str, str]) -> Optional[Tuple[str, str]]:
    """``('YYYYMMDD_HHMMSS', sample_no)`` of an FCS file.

    Taken from ``$FIL`` (the analyser's measurement file name, which the CSV
    exports are named after), else from ``$SMNO`` with ``$DATE`` and
    ``$BTIM``/``$ETIM``, else from the bracketed fields of the file name.
    """
    sample = safe_sample_no(keywords.get("$SMNO", ""))
    m = _BRACKETS.search(keywords.get("$FIL", ""))
    if m:
        fil_sample = safe_sample_no(m.group(2))
        if fil_sample and fil_sample.upper() in FCS_CHANNELS:  # a channel field, not a sample number
            fil_sample = None
        dt, ident = _fcs_datetime(m.group(1)), fil_sample or sample
        if dt and ident:
            return dt, ident
    date = keywords.get("$DATE", "").strip()
    for clock in (keywords.get("$BTIM", ""), keywords.get("$ETIM", "")):
        try:
            t = datetime.strptime(f"{date} {clock.strip()[:8]}", "%d-%b-%Y %H:%M:%S")
        except ValueError:
            continue
        if sample:
            return t.strftime("%Y%m%d_%H%M%S"), sample
    fields = _BRACKET_FIELDS.findall(name)
    if fields and fields[-1].strip().upper() in FCS_CHANNELS:
        fields = fields[:-1]  # the last field is the channel
    for i, field in enumerate(fields[:-1]):
        dt, ident = _fcs_datetime(field.strip()), safe_sample_no(fields[i + 1])
        if dt and ident:
            return dt, ident
    return None


def find_fcs_measurements(root: Path) -> Tuple[Dict[str, Dict[str, List[Path]]], Dict[str, int]]:
    """Group the FCS files below ``root`` as ``{'<datetime>_<sample>': {channel: [paths]}}``.

    Several files for one measurement and channel are copies, not parts: the
    conversion uses the first one that can be read. Empty or unreadable files
    and files of other channels are skipped; skipped files and copies are counted.
    """
    found: Dict[str, Dict[str, List[Path]]] = defaultdict(lambda: defaultdict(list))
    skipped: Dict[str, int] = defaultdict(int)
    for dirpath, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(files):
            if not name.lower().endswith(".fcs"):
                continue
            path = Path(dirpath) / name
            channel = fcs_channel(name)
            if channel not in VIEWS:
                skipped["of other channels (such as WPC)"] += 1
                continue
            try:
                if path.stat().st_size == 0:
                    skipped["empty"] += 1
                    continue
                ident = fcs_measurement(name, read_fcs_keywords(path))
            except (OSError, ValueError, UnicodeDecodeError):
                ident = None
            if ident is None:
                skipped["unreadable or without sample number and time"] += 1
                continue
            key = f"{ident[0]}_{ident[1]}"
            if found[key][channel]:
                skipped["further copies of a measurement and channel"] += 1
            found[key][channel].append(path)
    return found, skipped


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
        try:
            events = read_events(paths, channel)
            v, m = channel_views(events, channel) if events is not None else ({}, [])
        except (OSError, ValueError, KeyError) as exc:  # unreadable file: the channel is missing
            print(f"Warning: could not read the {channel} events of {job.key}: {exc}")
            events = None
        if events is None:
            missing.append(channel)
            continue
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
                  partial_match: bool = False, input_format: str = "sct") -> pd.DataFrame:
    """Convert one export folder; returns (and writes) the table of converted samples.

    ``input_format`` is ``"sct"`` (event CSVs in ``<export>/<sct_subdir>``) or
    ``"fcs"`` (FCS files anywhere below ``<export>``).
    ``<output_dir>/samples.csv`` is extended with the new samples; rows already
    in it (including any columns added by the user) are kept unchanged.
    """
    export, out = Path(export_dir), Path(output_dir)
    if input_format not in INPUT_FORMATS:
        raise ValueError(f"input_format must be one of {INPUT_FORMATS}, not {input_format!r}")
    if input_format == "fcs":
        if not export.is_dir():
            raise FileNotFoundError(f"Export folder {export} not found")
        measurements, skipped = find_fcs_measurements(export)
        if skipped:
            print("FCS files skipped: " + ", ".join(f"{n} {why}" for why, n in skipped.items()))
        if not measurements:
            raise ValueError(f"No WDF/WNR/PLT-F/RET FCS files recognised in {export}")
        print("FCS files have no RET log-FSC parameter: the ret_fsclog_sfl view is not written")
    else:
        if not (export / sct_subdir).is_dir():
            raise FileNotFoundError(f"No '{sct_subdir}' folder with event CSVs in {export}")
        measurements = find_measurements(export / sct_subdir, VIEWS)
        if not measurements:
            raise ValueError(f"No WDF/WNR/PLT-F/RET event files recognised in {export / sct_subdir}")
    table_path = next((p for p in export.iterdir() if p.name.lower() == output_data.lower()), None)
    table = OutputData(table_path, partial_match=partial_match) if table_path else None
    if table is None:
        print(f"Warning: no {output_data} in {export}; PLT/RBC histograms will be missing")

    jobs, rows, matches, invalid = [], [], defaultdict(int), []
    for key in sorted(measurements):
        dt_str, sample_no = key[:15], key[16:]
        try:
            analysed = datetime.strptime(dt_str, "%Y%m%d_%H%M%S")
        except ValueError:
            analysed = None
        if analysed is None or safe_sample_no(sample_no) != sample_no:
            invalid.append(key)
            continue
        target = out / dt_str[:4] / dt_str[4:6] / dt_str[6:8] / key
        rows.append({"Sample No.": sample_no, "analyser_datetime": analysed.strftime("%Y-%m-%d %H:%M:%S"),
                     "folder": str(target.relative_to(out))})
        if (target / "data.h5").exists() and not overwrite:
            continue
        hist, match = table.histograms(sample_no, analysed) if table is not None else ({}, "none")
        matches[match] += 1
        jobs.append(_Job(key, dict(measurements[key]), target, hist))

    if invalid:
        print(f"Warning: skipped {len(invalid)} measurements with an invalid date or sample number, "
              f"e.g. {invalid[0]!r}")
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

    def on_disk(table: pd.DataFrame) -> pd.DataFrame:
        exists = np.array([(out / f / "data.h5").exists() for f in table["folder"]], dtype=bool)
        return table[exists].reset_index(drop=True)

    samples = on_disk(pd.DataFrame(rows, columns=["Sample No.", "analyser_datetime", "folder"]))
    out.mkdir(parents=True, exist_ok=True)
    index = out / "samples.csv"
    if index.exists():  # several exports can share one store; keep existing rows as they are
        try:
            old = pd.read_csv(index, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        except UnicodeDecodeError:  # edited and saved in a legacy encoding
            old = pd.read_csv(index, dtype=str, keep_default_na=False, encoding="latin1")
        old = on_disk(old)
        samples = pd.concat([old, samples[~samples["folder"].isin(old["folder"])]], ignore_index=True)
    samples.to_csv(index, index=False)
    written = [m for v, m in results.values() if v]
    print(f"Wrote {len(written)} sample files ({sum(bool(m) for m in written)} with missing views)"
          + (f"; {len(results) - len(written)} measurements had no readable data" if len(written) < len(results)
             else "") + f"; index: {index}")
    return samples
