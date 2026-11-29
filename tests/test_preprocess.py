# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""Tests for the Sysmex export -> HDF5 conversion on a synthetic export."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from deepcbc import build_samples  # noqa: E402
from deepcbc.preprocess import density_view, parse_sct_filename  # noqa: E402


def test_parse_sct_filename():
    assert parse_sct_filename("WDF_[XN-00^00001][00-00_000][20200101_120000][   900000000001].116.csv") == \
        ("WDF", "20200101_120000", "900000000001")
    assert parse_sct_filename("PLTF_[XN-00^00001][x][20200102_130000][ 900000000002][000001].116(1).csv") == \
        ("PLTF", "20200102_130000", "900000000002")
    assert parse_sct_filename("wnr_XN-00_site_20200103_140000__A0000001.csv") == ("WNR", "20200103_140000", "A0000001")
    assert parse_sct_filename("ret_XN_20200103_140000_B42_1_.csv") == ("RET", "20200103_140000", "B42")
    assert parse_sct_filename("wdf_XN_20200103_140000_B42(1).csv") == ("WDF", "20200103_140000", "B42")
    assert parse_sct_filename("SAMPLING_[x][20200103_140000][1].csv") is None
    assert parse_sct_filename("WDF_notes.txt") is None


def _events(rng, n, cols):
    return pd.DataFrame({c: rng.integers(0, 256, n) for c in cols})


def test_prepare_store(tmp_path):
    rng = np.random.default_rng(0)
    export = tmp_path / "export"
    sct = export / "SCT"
    sct.mkdir(parents=True)
    sample, dt = "900000000001", "20200101_120000"
    tag = f"[XN-00^00001][00-00_000][{dt}][   {sample}].116"
    parts = {}
    for ch, cols in {"WDF": ["FSC", "SSC", "SFL"], "WNR": ["FSC", "SSC", "SFL"],
                     "PLTF": ["FSC", "SSC", "SFL"], "RET": ["SFL", "FSC", "FSClog", "SFLx2"]}.items():
        first = _events(rng, 500, cols)
        first.insert(0, "ParticleID", np.arange(500)); first.insert(0, "RepeatCount", 0)
        first.to_csv(sct / f"{ch}_{tag}.csv", index=False)
        parts[ch] = [first]
    # a second part of the WDF measurement, with its columns in another order
    extra = _events(rng, 300, ["SFL", "FSC", "SSC"])
    extra.insert(1, "ParticleID", np.arange(500, 800))
    extra.to_csv(sct / f"WDF_{tag}(1).csv", index=False)
    parts["WDF"].append(extra)

    # a second measurement whose only candidate rows have a blank or unrelated sample number
    other, other_dt = "900000000002", "20200101_121500"
    for ch in ("WDF", "WNR"):
        _events(rng, 200, ["FSC", "SSC", "SFL"]).to_csv(
            sct / f"{ch}_[XN-00^00001][00-00_000][{other_dt}][   {other}].116.csv", index=False)

    plt_hist, rbc_hist = rng.integers(0, 400, 128), rng.integers(0, 9000, 128)
    bins = [f"RBC_RAW_{i:03d}" for i in range(128)] + [f"PLT_RAW_{i:03d}" for i in range(128)]
    row = {"Sample No.": sample, "AnalyzeDate": "2020/1/1", "AnalyzeTime": "12:00:00",
           **{f"RBC_RAW_{i:03d}": v for i, v in enumerate(rbc_hist)},
           **{f"PLT_RAW_{i:03d}": v for i, v in enumerate(plt_hist)}}
    decoy = dict(row, **{"Sample No.": "999", "AnalyzeTime": "12:04:00"})
    blank = dict(row, **{"Sample No.": "", "AnalyzeTime": "12:15:00"})
    order = ["Sample No.", "AnalyzeDate", "AnalyzeTime"] + list(rng.permutation(bins))  # bins out of order
    pd.DataFrame([decoy, row, blank])[order].to_csv(export / "OutputData.csv", index=False)

    store = tmp_path / "store"
    subprocess.run([sys.executable, "scripts/prepare_data.py", "--export-dir", export,
                    "--output-dir", store], cwd=ROOT, check=True)
    h5 = store / "2020/01/01" / f"{dt}_{sample}" / "data.h5"
    with h5py.File(h5) as f:
        assert len(f) == 13 and all(f[k].dtype == np.float16 for k in f)
        wdf = pd.concat(parts["WDF"], ignore_index=True)
        expected = density_view(wdf["FSC"].values.astype(np.float32), wdf["SSC"].values.astype(np.float32), 25.0)
        np.testing.assert_array_equal(f["wdf_fsc_ssc"][()], expected.astype(np.float16))
        ret = parts["RET"][0]
        expected = density_view(ret["FSClog"].values.astype(np.float32), ret["SFL"].values.astype(np.float32),
                                750.0, 2500.0 / 750.0)
        np.testing.assert_array_equal(f["ret_fsclog_sfl"][()], expected.astype(np.float16))
        np.testing.assert_array_equal(f["plt_raw"][()], (plt_hist / 190.0).astype(np.float16))
        np.testing.assert_array_equal(f["rbc_raw"][()], (rbc_hist / 4500.0).astype(np.float16))

    with h5py.File(store / "2020/01/01" / f"{other_dt}_{other}" / "data.h5") as f:
        assert "plt_raw" not in f and "rbc_raw" not in f  # not matched to the blank row
        assert sorted(f) == ["wdf_fsc_sfl", "wdf_fsc_ssc", "wdf_ssc_sfl", "wnr_fsc_sfl", "wnr_fsc_ssc", "wnr_ssc_sfl"]

    index = pd.read_csv(store / "samples.csv", dtype={"Sample No.": str})
    assert sorted(index["Sample No."]) == [sample, other]
    found = build_samples(str(store / "samples.csv"), str(store), require="none")
    assert len(found) == 2


def test_prepare_store_errors(tmp_path):
    import pytest
    from deepcbc.preprocess import prepare_store

    with pytest.raises(FileNotFoundError):
        prepare_store(str(tmp_path), str(tmp_path / "out"))
    (tmp_path / "SCT").mkdir()
    with pytest.raises(ValueError):
        prepare_store(str(tmp_path), str(tmp_path / "out"))


def _export(root, sample, dt, rows, wdf_events):
    sct = root / "SCT"
    sct.mkdir(parents=True)
    tag = f"[XN-00^00001][00-00_000][{dt}][   {sample}].116"
    wdf_events.to_csv(sct / f"WDF_{tag}.csv", index=False)
    bins = {f"PLT_RAW_{i:03d}": 1 for i in range(128)} | {f"RBC_RAW_{i:03d}": 2 for i in range(128)}
    pd.DataFrame([{**r, **bins} for r in rows]).to_csv(root / "OutputData.csv", index=False)


def test_partial_match_is_opt_in_and_empty_views_are_missing(tmp_path):
    from deepcbc.preprocess import prepare_store

    rng = np.random.default_rng(1)
    events = _events(rng, 300, ["FSC", "SSC", "SFL"])
    events["SFL"] = 300  # every SFL value outside [0, 255]: the views using SFL have no valid event
    row = {"Sample No.": "X900000000003", "AnalyzeDate": "2020/1/1", "AnalyzeTime": "12:00:00"}
    _export(tmp_path / "export", "900000000003", "20200101_120000", [row], events)
    h5 = "2020/01/01/20200101_120000_900000000003/data.h5"

    prepare_store(str(tmp_path / "export"), str(tmp_path / "exact"))
    with h5py.File(tmp_path / "exact" / h5) as f:
        assert sorted(f) == ["wdf_fsc_ssc"]  # no partial match by default; SFL views empty
    prepare_store(str(tmp_path / "export"), str(tmp_path / "partial"), partial_match=True)
    with h5py.File(tmp_path / "partial" / h5) as f:
        assert {"plt_raw", "rbc_raw", "wdf_fsc_ssc"} == set(f)


def test_reconversion_keeps_user_columns(tmp_path):
    from deepcbc.preprocess import prepare_store

    rng = np.random.default_rng(2)
    row = {"Sample No.": "900000000004", "AnalyzeDate": "2020/1/1", "AnalyzeTime": "12:00:00"}
    _export(tmp_path / "export", "900000000004", "20200101_120000", [row], _events(rng, 300, ["FSC", "SSC", "SFL"]))
    store = tmp_path / "store"
    prepare_store(str(tmp_path / "export"), str(store))
    index = pd.read_csv(store / "samples.csv", dtype={"Sample No.": str})
    index["FERR"] = 12.0
    index.to_csv(store / "samples.csv", index=False)
    prepare_store(str(tmp_path / "export"), str(store), overwrite=True)
    again = pd.read_csv(store / "samples.csv", dtype={"Sample No.": str})
    assert again["FERR"].tolist() == [12.0] and len(again) == 1


def test_build_samples_handles_empty_and_unusable(tmp_path):
    csv = tmp_path / "s.csv"
    pd.DataFrame({"Sample No.": ["A1"], "analyser_datetime": ["2020-01-01 12:00:00"], "FERR": [np.nan]}).to_csv(csv, index=False)
    assert build_samples(str(csv), str(tmp_path), ["FERR"], require="all").empty  # no KeyError
    folder = tmp_path / "2020/01/01/20200101_120000_A1"
    folder.mkdir(parents=True)
    with h5py.File(folder / "data.h5", "w") as f:
        f["unrelated"] = np.zeros(3)
    assert len(build_samples(str(csv), str(tmp_path), require="none")) == 1
    assert build_samples(str(csv), str(tmp_path), require="none", channels=["wdf_fsc_ssc"]).empty
