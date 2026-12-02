# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""Data loading for the released DeepCBC encoder.

Loads per-channel 2D scattergrams and 1D histograms from the HDF5 sample store
and builds PyTorch datasets/loaders. Only the model inputs are read; no
demographic/tabular preprocessing is included.

Expected on-disk layout (one HDF5 file per sample)::

    <data_dir>/<YYYY>/<MM>/<DD>/<YYYYMMDD_HHMMSS>_<SampleNo>/data.h5

Each ``data.h5`` contains a dataset per channel name (see config.DATASETS_2D /
DATASETS_1D). A companion CSV provides, per row, the columns ``Sample No.``,
``Date`` (YYYY/MM/DD or YYYY-MM-DD), ``Time`` (HH:MM:SS) and any target columns.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import List, Optional, Sequence

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .config import DATASETS_1D, DATASETS_2D, GRID_SIZE_2D


# ---------------------------------------------------------------------------
# HDF5 helpers
# ---------------------------------------------------------------------------
_NA_VALUES = ["", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
              "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null"]  # pandas' defaults


def get_folder_path(data_dir: str, new_date_time: str, sample_no: str) -> str:
    """Build ``<data_dir>/YYYY/MM/DD/<new_date_time>_<sample_no>``."""
    date_str = new_date_time[:8]
    year, month, day = date_str[:4], date_str[4:6], date_str[6:8]
    return os.path.join(data_dir, year, month, day, f"{new_date_time}_{sample_no}")


class _H5Cache:
    """Small LRU cache of open read-only HDF5 files (per worker process)."""

    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self.cache: dict = {}
        self.access: dict = {}
        self._t = 0

    def get(self, path: str):
        if path in self.cache:
            self._t += 1
            self.access[path] = self._t
            return self.cache[path]
        if len(self.cache) >= self.max_size:
            oldest = min(self.access, key=self.access.get)
            try:
                self.cache[oldest].close()
            except Exception:
                pass
            del self.cache[oldest], self.access[oldest]
        f = h5py.File(path, "r")
        self._t += 1
        self.cache[path] = f
        self.access[path] = self._t
        return f


_file_cache = _H5Cache()
_unreadable: set = set()


def augment_1d_vector(vector: np.ndarray, max_neighbours: int) -> np.ndarray:
    """Random smoothing + multiplicative noise for 1D histograms (train only)."""
    if np.random.random() < 0.7 and max_neighbours > 0:
        n = np.random.randint(0, max_neighbours + 1)
        if n > 0:
            kernel = np.ones(2 * n + 1) / (2 * n + 1)
            smoothed = np.convolve(vector, kernel, mode="same")
            smoothed[:n] = vector[:n]
            smoothed[-n:] = vector[-n:]
            vector = smoothed
    if np.random.random() < 0.7:
        vector = vector * (1.0 + np.random.randn(len(vector)) * 0.1)
    return np.maximum(vector, 0.0)


# ---------------------------------------------------------------------------
# Sample table construction
# ---------------------------------------------------------------------------
def _add_datetime_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "analyser_datetime" not in df.columns:
        if not {"Date", "Time"}.issubset(df.columns):
            raise ValueError("CSV must contain either 'analyser_datetime' or both 'Date' and 'Time'")
        df["analyser_datetime"] = df["Date"].astype(str).str.replace("/", "-") + " " + df["Time"].astype(str)
    df["new_date_time"] = pd.to_datetime(
        df["analyser_datetime"], format="%Y-%m-%d %H:%M:%S"
    ).dt.strftime("%Y%m%d_%H%M%S")
    return df


def build_samples(
    csv_path: str,
    data_dir: str,
    target_columns: Sequence[str] = (),
    require: str = "all",
    dataset_frac: float = 1.0,
    seed: int = 47,
    channels: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Return a DataFrame of samples that have an HDF5 file on disk.

    Args:
        csv_path: clinical CSV with Sample No./Date/Time and target columns.
        data_dir: root of the HDF5 sample store.
        target_columns: columns required to be present (see ``require``).
        require: ``"all"`` keeps rows with all targets non-null; ``"any"`` keeps
            rows with at least one target non-null; ``"none"`` skips filtering.
        dataset_frac: optionally subsample the CSV before checking files.
        seed: RNG seed for subsampling.
        channels: if given, also require the file to hold at least one of these
            datasets (samples without any usable input channel are dropped).
    """
    target_columns = list(target_columns)
    wanted = {"Sample No.", "Date", "Time", "analyser_datetime", *target_columns}
    # sample numbers are kept verbatim (e.g. "NA"); other columns use the usual missing-value markers
    read = dict(usecols=lambda c: c in wanted, dtype={"Sample No.": str}, keep_default_na=False,
                na_values={c: _NA_VALUES for c in wanted if c != "Sample No."})
    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig", **read)
    except UnicodeDecodeError:  # tables saved in a legacy encoding
        df = pd.read_csv(csv_path, encoding="latin1", **read)
    missing = [c for c in ["Sample No.", *target_columns] if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing column(s): {missing}")
    df = df[df["Sample No."].str.strip() != ""]
    if 0.0 < dataset_frac < 1.0:
        df = df.sample(frac=dataset_frac, random_state=seed).reset_index(drop=True)
    df = _add_datetime_columns(df)

    if target_columns and require != "none":
        before = len(df)
        if require == "all":
            df = df.dropna(subset=target_columns)
        elif require == "any":
            df = df[df[target_columns].notna().any(axis=1)]
        else:
            raise ValueError(f"require must be 'all', 'any' or 'none', got {require!r}")
        print(f"Dropped {before - len(df)} rows missing target(s) {target_columns} (require={require})")

    df = df.reset_index(drop=True)
    keep = np.zeros(len(df), dtype=bool)
    no_channel = 0
    for i, row in tqdm(df.iterrows(), total=len(df), desc="Checking HDF5 files"):
        path = os.path.join(get_folder_path(data_dir, row["new_date_time"], str(row["Sample No."])), "data.h5")
        if not os.path.exists(path):
            continue
        if channels is not None:
            try:
                with h5py.File(path, "r") as f:
                    usable = any(c in f for c in channels)
            except OSError:
                usable = False
            if not usable:
                no_channel += 1
                continue
        keep[i] = True
    df = df[keep].reset_index(drop=True)
    print(f"Found HDF5 data for {len(df)} samples"
          + (f" ({no_channel} more skipped: no usable input channel)" if no_channel else ""))

    cols = ["Sample No.", "analyser_datetime"] + [c for c in target_columns if c in df.columns]
    return df[list(dict.fromkeys(cols))].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class CBCDataset(Dataset):
    """Loads per-channel densities + target values for each sample.

    Each item is a tuple::

        (densities_2d, densities_1d, targets, sample_no, mask_2d, mask_1d)

    where ``densities_2d`` / ``densities_1d`` are lists of tensors (one per
    channel), ``targets`` is a float32 vector over ``target_columns`` (NaN where
    missing), and ``mask_2d`` / ``mask_1d`` are float vectors (1.0 present,
    0.0 missing) matching the channel order.
    """

    def __init__(
        self,
        data_dir: str,
        samples: pd.DataFrame,
        target_columns: Sequence[str] = (),
        datasets_2d: Optional[List[str]] = None,
        datasets_1d: Optional[List[str]] = None,
        grid_size_2d: int = GRID_SIZE_2D,
        is_train: bool = False,
        use_aug: bool = False,
    ):
        self.data_dir = data_dir
        self.samples = samples.reset_index(drop=True)
        self.target_columns = list(target_columns)
        self.datasets_2d = list(DATASETS_2D if datasets_2d is None else datasets_2d)
        self.datasets_1d = list(DATASETS_1D if datasets_1d is None else datasets_1d)
        self.grid_size_2d = grid_size_2d
        self.is_train = is_train
        self.use_aug = use_aug

    def __len__(self):
        return len(self.samples)

    def _h5(self, row):
        dt = datetime.strptime(row["analyser_datetime"], "%Y-%m-%d %H:%M:%S")
        folder = get_folder_path(self.data_dir, dt.strftime("%Y%m%d_%H%M%S"), str(row["Sample No."]))
        return _file_cache.get(os.path.join(folder, "data.h5"))

    def _read(self, h5, name, ndim):
        """One channel as float32, or None if absent, unreadable, mis-shaped or non-finite."""
        if h5 is None or name not in h5:
            return None
        try:
            data = np.array(h5[name]).astype(np.float32)
        except Exception:
            return None
        data = data.squeeze() if ndim == 1 else data
        if data.ndim != ndim or data.size == 0 or not np.isfinite(data).all():
            return None
        return data

    def _load_2d(self, h5):
        out, mask = [], torch.ones(len(self.datasets_2d))
        for i, name in enumerate(self.datasets_2d):
            data = self._read(h5, name, 2)
            if data is not None:
                t = torch.from_numpy(data)
                if t.shape[-2:] != (self.grid_size_2d, self.grid_size_2d):
                    t = torch.nn.functional.interpolate(
                        t.unsqueeze(0).unsqueeze(0),
                        size=(self.grid_size_2d, self.grid_size_2d),
                        mode="bilinear", align_corners=False,
                    ).squeeze(0).squeeze(0)
                out.append(t)
            else:
                out.append(torch.zeros((self.grid_size_2d, self.grid_size_2d)))
                mask[i] = 0.0
        return out, mask

    def _load_1d(self, h5):
        out, mask = [], torch.ones(len(self.datasets_1d))
        for i, name in enumerate(self.datasets_1d):
            data = self._read(h5, name, 1)
            if data is not None and data.shape == (128,):
                if self.is_train and self.use_aug:
                    max_neighbours = 3 if name == "plt_raw" else 1
                    data = augment_1d_vector(data, max_neighbours).astype(np.float32)
                out.append(torch.from_numpy(np.ascontiguousarray(data)))
            else:
                out.append(torch.zeros(128))
                mask[i] = 0.0
        return out, mask

    def __getitem__(self, idx):
        row = self.samples.loc[idx]
        try:
            h5 = self._h5(row)
        except Exception as exc:  # unreadable file: every channel is masked out
            h5 = None
            key = (str(row["Sample No."]), str(row["analyser_datetime"]))
            if key not in _unreadable:
                _unreadable.add(key)
                print(f"Warning: could not read data for sample {key[0]} ({key[1]}): {exc}")
        d2d, m2d = self._load_2d(h5)
        d1d, m1d = self._load_1d(h5)
        if self.target_columns:
            targets = row[self.target_columns].to_numpy(dtype=np.float32)
        else:
            targets = np.zeros(0, dtype=np.float32)
        return d2d, d1d, torch.from_numpy(targets), str(row["Sample No."]), m2d, m1d


# ---------------------------------------------------------------------------
# Channel masking + loader convenience
# ---------------------------------------------------------------------------
def build_ablation_mask(batch_size, channels_to_zero, datasets_2d, datasets_1d, device):
    """Deterministic mask that zeroes channels whose name starts with a prefix."""
    m2d = torch.ones(batch_size, len(datasets_2d), device=device)
    m1d = torch.ones(batch_size, len(datasets_1d), device=device)
    for prefix in channels_to_zero or []:
        p = prefix.lower()
        for i, name in enumerate(datasets_2d):
            if name.lower().startswith(p):
                m2d[:, i] = 0.0
        for i, name in enumerate(datasets_1d):
            if name.lower().startswith(p):
                m1d[:, i] = 0.0
    return m2d, m1d


def make_loader(dataset: CBCDataset, batch_size=128, shuffle=False, num_workers=8,
                sampler=None, drop_last=False) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(shuffle and sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
