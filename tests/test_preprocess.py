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
import pytest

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
    from deepcbc.preprocess import prepare_store

    with pytest.raises(FileNotFoundError):
        prepare_store(str(tmp_path), str(tmp_path / "out"))
    (tmp_path / "SCT").mkdir()
    with pytest.raises(ValueError):
        prepare_store(str(tmp_path), str(tmp_path / "out"))
    _events(np.random.default_rng(9), 50, ["FSC", "SSC", "SFL"]).to_csv(
        tmp_path / "SCT" / "WDF_[XN-00^00001][00-00_000][20201340_120000][   900000000009].116.csv", index=False)
    for _ in range(2):  # a new and an existing store
        assert prepare_store(str(tmp_path), str(tmp_path / "out")).empty
    assert pd.read_csv(tmp_path / "out" / "samples.csv").columns.tolist() == ["Sample No.", "analyser_datetime", "folder"]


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


# ---------------------------------------------------------------------------
# FCS input
# ---------------------------------------------------------------------------
def _write_fcs(path, params, keywords, bits=8, big_endian=False, offsets_in_header=True):
    """Minimal list-mode FCS 3.0 writer: ``params`` maps parameter name -> (values, range)."""
    names = list(params)
    n = len(next(iter(params.values()))[0])
    order = ">" if big_endian else "<"
    code = "f" if keywords.get("$DATATYPE") in ("F", "D") else "u"
    data = np.stack([np.asarray(params[k][0]) for k in names], axis=1).astype(f"{order}{code}{bits // 8}").tobytes()
    kw = {"$BYTEORD": ("4,3,2,1" if big_endian else "1,2,3,4") if bits > 8 else "1,2,3,4",
          "$DATATYPE": "I", "$MODE": "L", "$NEXTDATA": "0", "$PAR": str(len(names)), "$TOT": str(n), **keywords}
    for i, k in enumerate(names, 1):
        kw.update({f"$P{i}N": k, f"$P{i}B": str(bits), f"$P{i}R": str(params[k][1]), f"$P{i}E": "0,0"})

    def text_for(begin):
        kw2 = dict(kw, **{"$BEGINDATA": f"{begin:010d}", "$ENDDATA": f"{begin + len(data) - 1:010d}"})
        return ("/" + "".join(f"{k}/{str(v).replace('/', '//')}/" for k, v in kw2.items())).encode("utf-8")

    text = text_for(0)
    begin = 58 + len(text_for(58 + len(text)))
    text = text_for(begin)
    assert 58 + len(text) == begin
    d0, d1 = (begin, begin + len(data) - 1) if offsets_in_header else (0, 0)
    header = b"FCS3.0    " + b"".join(f"{v:>8}".encode() for v in (58, 57 + len(text), d0, d1, 0, 0))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(header + text + data)


def _fcs_keywords_for(sample, dt):
    return {"$FIL": f"[XN-00^00001][00-00_000][{dt}][   {sample}].116", "$SMNO": sample,
            "$SYSMEX_WBC": "5.0 10^9/L"}  # a '/' inside a value is written doubled


def test_fcs_matches_sct(tmp_path):
    """The same events as SCT CSVs and as FCS files give the same views (FCS has no RET log-FSC)."""
    rng = np.random.default_rng(3)
    sample, dt = "900000000005", "20200101_120000"
    tag = f"[XN-00^00001][00-00_000][{dt}][   {sample}].116"
    fcs_dir = tmp_path / "fcs_export" / "200101" / "qc-1"  # any folder layout
    sct = tmp_path / "sct_export" / "SCT"
    sct.mkdir(parents=True)
    fcs_name = f"[XN-00^00001][00-00 (Build 000)][Fcs][01012020_120000][{sample}]"  # day-first date in the name
    kw = _fcs_keywords_for(sample, dt)
    for ch, fcs_ch in [("WDF", "WDF"), ("WNR", "WNR"), ("PLTF", "PLT-F")]:
        ev = _events(rng, 900, ["SSC", "SFL", "FSC", "FSCW"])
        ev.iloc[:600].to_csv(sct / f"{ch}_{tag}.csv", index=False)  # SCT splits the events over two files
        ev.iloc[600:].to_csv(sct / f"{ch}_{tag}(1).csv", index=False)
        _write_fcs(fcs_dir / f"{fcs_name}[{fcs_ch}].fcs", {c: (ev[c], 256) for c in ev}, kw)
    ret = pd.DataFrame({"SFL": rng.integers(0, 256, 700), "FSC": rng.integers(0, 256, 700),
                        "FSClog": rng.integers(0, 256, 700), "SFLx2": rng.integers(0, 512, 700)})
    ret.to_csv(sct / f"RET_{tag}.csv", index=False)
    _write_fcs(fcs_dir / f"{fcs_name}[RET].fcs",
               {"SFL": (ret["SFLx2"], 512), "FSC": (ret["FSC"], 256), "SSC": (ret["FSC"], 256),
                "SFL_EXT": (ret["SFL"], 256)}, kw, bits=16)
    _write_fcs(fcs_dir / f"{fcs_name}[WPC].fcs", {"FSC": ([1, 2], 256)}, kw)  # not a model input
    hist = {f"PLT_RAW_{i:03d}": i for i in range(128)} | {f"RBC_RAW_{i:03d}": 2 * i for i in range(128)}
    table = pd.DataFrame([{"Sample No.": sample, "AnalyzeDate": "2020/1/1", "AnalyzeTime": "12:00:00", **hist}])
    table.to_csv(tmp_path / "sct_export" / "OutputData.csv", index=False)

    subprocess.run([sys.executable, "scripts/prepare_data.py", "--export-dir", tmp_path / "sct_export",
                    "--output-dir", tmp_path / "sct_store"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "scripts/prepare_data.py", "--input-format", "fcs",
                    "--export-dir", tmp_path / "fcs_export", "--output-dir", tmp_path / "fcs_store"],
                   cwd=ROOT, check=True)
    h5 = Path("2020/01/01") / f"{dt}_{sample}" / "data.h5"
    with h5py.File(tmp_path / "sct_store" / h5) as a, h5py.File(tmp_path / "fcs_store" / h5) as b:
        assert set(a) - set(b) == {"ret_fsclog_sfl", "plt_raw", "rbc_raw"} and set(b) <= set(a)
        for k in b:
            np.testing.assert_array_equal(a[k][()], b[k][()])
    index = pd.read_csv(tmp_path / "fcs_store" / "samples.csv", dtype={"Sample No.": str})
    assert index["Sample No."].tolist() == [sample] and index["analyser_datetime"].tolist() == ["2020-01-01 12:00:00"]

    # converting the FCS export into the SCT store leaves the existing measurement as it is
    from deepcbc.preprocess import prepare_store
    prepare_store(str(tmp_path / "fcs_export"), str(tmp_path / "sct_store"), input_format="fcs")
    with h5py.File(tmp_path / "sct_store" / h5) as a:
        assert "ret_fsclog_sfl" in a and "plt_raw" in a
    assert len(pd.read_csv(tmp_path / "sct_store" / "samples.csv")) == 1

    # with an OutputData.csv next to the FCS files, the histograms are added
    table.to_csv(tmp_path / "fcs_export" / "OutputData.csv", index=False)
    prepare_store(str(tmp_path / "fcs_export"), str(tmp_path / "fcs_store"), input_format="fcs", overwrite=True)
    with h5py.File(tmp_path / "sct_store" / h5) as a, h5py.File(tmp_path / "fcs_store" / h5) as b:
        assert set(a) - set(b) == {"ret_fsclog_sfl"}
        np.testing.assert_array_equal(a["rbc_raw"][()], b["rbc_raw"][()])


def test_read_fcs_formats_and_identification(tmp_path):
    from deepcbc.preprocess import fcs_measurement, read_fcs

    values = np.array([[0, 300], [511, 7], [65535, 1]])
    kw = {"$SMNO": "A1", "$DATE": "01-FEB-2021", "$ETIM": "09:08:07", "$COM": "a//b", "$LEAD": "/x", "$TRAIL": "y/",
          "$ONLY": "/", "$NAME": "Ü7"}
    for big, in_header in [(False, True), (True, False)]:
        f = tmp_path / f"x_{big}_{in_header}[WDF].fcs"
        _write_fcs(f, {"FSC": (values[:, 0], 1024), "SSC": (values[:, 1], 1024)}, kw, bits=16,
                   big_endian=big, offsets_in_header=in_header)
        events, keywords = read_fcs(f)
        np.testing.assert_array_equal(events["FSC"], values[:, 0])
        np.testing.assert_array_equal(events["SSC"], values[:, 1])
        assert keywords["$COM"] == "a//b" and keywords["$SMNO"] == "A1"  # escaped delimiters round-trip
        assert keywords["$LEAD"] == "/x" and keywords["$TRAIL"] == "y/" and keywords["$ETIM"] == "09:08:07"
        assert keywords["$ONLY"] == "/" and keywords["$NAME"] == "Ü7" and keywords["$PAR"] == "2"
    # sample and time: $FIL first, then $SMNO with $DATE/$ETIM, then the bracketed file name
    assert fcs_measurement("x.fcs", _fcs_keywords_for("B2", "20210101_101010")) == ("20210101_101010", "B2")
    assert fcs_measurement("x.fcs", kw) == ("20210201_090807", "A1")
    assert fcs_measurement("[XN][Fcs][02032021_040506][ C3 ][RET].fcs", {}) == ("20210302_040506", "C3")
    assert fcs_measurement("[XN][20210302_040506][ C3 ][RET].fcs", {}) == ("20210302_040506", "C3")
    assert fcs_measurement("[XN][RET].fcs", {}) is None
    # a channel field is never taken as the sample number
    assert fcs_measurement("x.fcs", {"$FIL": "[XN][20210102_101010][WDF].fcs", "$SMNO": "E5"}) == ("20210102_101010", "E5")
    assert fcs_measurement("WDF_[20210102_101010][ABC].fcs", {}) == ("20210102_101010", "ABC")

    from deepcbc.preprocess import fcs_channel
    assert fcs_channel("[XN][x][PLT-F].fcs") == "PLTF" and fcs_channel("WDF_[x][ABC].fcs") == "WDF"
    assert fcs_channel("WDF_[x][WNR].fcs") is None and fcs_channel("[XN][x][ABC].fcs") is None

    # malformed files are rejected rather than misread
    bad = [({"$BYTEORD": "1"}, 16), ({"$BYTEORD": "3,4,1,2"}, 16), ({"$BYTEORD": "1,2"}, 32), ({"$TOT": "-1"}, 8)]
    for i, (override, bits) in enumerate(bad):
        f = tmp_path / f"bad{i}[WDF].fcs"
        _write_fcs(f, {"FSC": ([1, 2], 256), "SSC": ([3, 4], 256)}, override, bits=bits)
        with pytest.raises(ValueError):
            read_fcs(f)
    for big in (False, True):  # 8-byte doubles with the standard four-entry byte order
        f = tmp_path / f"d{big}[WDF].fcs"
        _write_fcs(f, {"FSC": ([1.5, 2.25], 256)}, {"$DATATYPE": "D"}, bits=64, big_endian=big)
        np.testing.assert_array_equal(read_fcs(f)[0]["FSC"], [1.5, 2.25])
    f = tmp_path / "dup[WDF].fcs"
    _write_fcs(f, {"FSC": ([1, 2], 256), "fsc": ([3, 4], 256)}, {})
    with pytest.raises(ValueError):
        read_fcs(f)


def test_fcs_copies_empty_and_broken_files(tmp_path, capsys):
    from deepcbc.preprocess import prepare_store

    rng = np.random.default_rng(4)
    export = tmp_path / "export"
    kw = _fcs_keywords_for("900000000006", "20200101_120000")
    wdf, wdf_copy, wnr = (_events(rng, 400, ["FSC", "SSC", "SFL"]) for _ in range(3))
    _write_fcs(export / "a" / "m[WDF].fcs", {c: (wdf[c], 256) for c in wdf}, kw)
    _write_fcs(export / "b" / "m[WDF].fcs", {c: (wdf_copy[c], 256) for c in wdf_copy}, kw)  # copy: not used
    _write_fcs(export / "a" / "m[WNR].fcs", {c: (wnr[c], 256) for c in wnr}, kw)
    good = (export / "a" / "m[WNR].fcs").read_bytes()
    (export / "a" / "m[WNR].fcs").write_bytes(good[:-100])  # truncated first copy ...
    (export / "b" / "m[WNR].fcs").write_bytes(good)  # ... so the intact second copy is used
    _write_fcs(export / "a" / "m[RET].fcs", {"FSC": (wnr["FSC"], 256)}, kw)
    # declare a DATA segment 100 bytes shorter than $TOT x $PAR, followed by 100 other bytes
    raw = (export / "a" / "m[RET].fcs").read_bytes()
    end = int(raw[34:42])
    raw = raw[:34] + f"{end - 100:>8}".encode() + raw[42:]
    raw = raw.replace(f"$ENDDATA/{end:010d}".encode(), f"$ENDDATA/{end - 100:010d}".encode())
    (export / "a" / "m[RET].fcs").write_bytes(raw)
    pltf = _events(rng, 400, ["FSC", "SSC", "SFL"])
    _write_fcs(export / "a" / "m[PLT-F].fcs", {"FSCW": (pltf["FSC"], 256)}, kw)  # first copy gives no view ...
    _write_fcs(export / "b" / "m[PLT-F].fcs", {c: (pltf[c], 256) for c in pltf}, kw)  # ... so this one is used
    (export / "b" / "m[RET].fcs").write_bytes(b"")  # empty copy
    (tmp_path / "no_fcs").mkdir()
    with pytest.raises(ValueError):
        prepare_store(str(tmp_path / "no_fcs"), str(tmp_path / "out"), input_format="fcs")
    with pytest.raises(FileNotFoundError):
        prepare_store(str(tmp_path / "missing"), str(tmp_path / "out"), input_format="fcs")
    prepare_store(str(export), str(tmp_path / "store"), input_format="fcs")
    log = capsys.readouterr().out
    assert "1 empty" in log and "3 further copies" in log and "could not read the RET events" in log
    with h5py.File(tmp_path / "store/2020/01/01/20200101_120000_900000000006/data.h5") as f:
        assert sorted(f) == sorted(f"{c}_{v}" for c in ("pltf", "wdf", "wnr") for v in ("fsc_sfl", "fsc_ssc", "ssc_sfl"))
        for name, ev in [("wdf_fsc_ssc", wdf), ("wnr_fsc_ssc", wnr), ("pltf_fsc_ssc", pltf)]:
            expected = density_view(ev["FSC"].values.astype(np.float32), ev["SSC"].values.astype(np.float32), 25.0)
            np.testing.assert_array_equal(f[name][()], expected.astype(np.float16))


def test_fcs_identification_is_validated(tmp_path, capsys):
    from deepcbc.preprocess import fcs_measurement, prepare_store, read_fcs

    # $FIL with a day-first date is normalised; an invalid one falls back to $SMNO with $DATE/$ETIM
    assert fcs_measurement("x.fcs", {"$FIL": "[XN][02012021_101010][ D4 ].116"}) == ("20210102_101010", "D4")
    bad = {"$FIL": "[XN][20211399_101010][ D4 ].116", "$SMNO": "D4", "$DATE": "02-JAN-2021",
           "$BTIM": "xx", "$ETIM": "10:10:10"}
    assert fcs_measurement("x.fcs", bad) == ("20210102_101010", "D4")
    # a sample number that is not a single folder name is rejected
    assert fcs_measurement("x.fcs", {"$FIL": "[XN][20210102_101010][../../x].116"}) is None
    assert fcs_measurement("[XN][20210102_101010][a/b][WDF].fcs", {}) is None
    # unknown byte order of multi-byte data is an error, not a guess
    f = tmp_path / "e[WDF].fcs"
    _write_fcs(f, {"FSC": ([1, 2], 256)}, {}, bits=16)
    f.write_bytes(f.read_bytes().replace(b"$BYTEORD/1,2,3,4/", b"$BYTEORD/3,4,1,2/"))
    with pytest.raises(ValueError):
        read_fcs(f)

    # literal sample numbers such as "NA" survive conversion, the index and encoding lookups
    rng = np.random.default_rng(5)
    ev = _events(rng, 300, ["FSC", "SSC", "SFL"])
    export = tmp_path / "export"
    _write_fcs(export / "n[WDF].fcs", {c: (ev[c], 256) for c in ev}, _fcs_keywords_for("NA", "20200101_120000"))
    _write_fcs(tmp_path / "export2" / "n[WDF].fcs", {c: (ev[c], 256) for c in ev},
               _fcs_keywords_for("Ü7", "20200101_130000"))
    _write_fcs(export / "u[WDF].fcs", {c: (ev[c], 256) for c in ev}, {"$FIL": "[XN][20200101_120000][a\\b].116"})
    store = tmp_path / "store"
    prepare_store(str(export), str(store), input_format="fcs")
    assert "1 unreadable or without sample number and time" in capsys.readouterr().out
    prepare_store(str(tmp_path / "export2"), str(store), input_format="fcs")  # extends the index
    index = pd.read_csv(store / "samples.csv", dtype=str, keep_default_na=False)
    assert index["Sample No."].tolist() == ["NA", "Ü7"]
    found = build_samples(str(store / "samples.csv"), str(store), require="none", channels=["wdf_fsc_ssc"])
    assert found["Sample No."].tolist() == ["NA", "Ü7"]
