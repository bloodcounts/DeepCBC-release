# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""End-to-end smoke test on a small synthetic HDF5 store.

Runs all three scripts on random data, so the code can be checked without
access to the (restricted) participant data. Run with ``uv run pytest``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from deepcbc import DeepCBCEncoder, config, get_folder_path  # noqa: E402

RELEASED = ROOT / "checkpoints" / "deepcbc_encoder.pt"
RELEASED_FULL = ROOT / "checkpoints" / "deepcbc_vae.pt"


def _write_store(root: Path, n: int, split: str, rng: np.random.Generator) -> Path:
    rows = []
    for i in range(n):
        dt = pd.Timestamp("2020-01-01 08:00:00") + pd.Timedelta(minutes=37 * i, seconds=len(split))
        sample_no = f"S{split}{i:04d}"
        folder = Path(get_folder_path(str(root / "hdf5"), dt.strftime("%Y%m%d_%H%M%S"), sample_no))
        folder.mkdir(parents=True, exist_ok=True)
        with h5py.File(folder / "data.h5", "w") as f:
            for name in config.DATASETS_2D:
                f[name] = rng.random((config.GRID_SIZE_2D, config.GRID_SIZE_2D), dtype=np.float32)
            for name in config.DATASETS_1D:
                f[name] = rng.random(128, dtype=np.float32)
        rows.append({
            "Sample No.": sample_no,
            "Date": dt.strftime("%Y/%m/%d"),
            "Time": dt.strftime("%H:%M:%S"),
            "FERR": float(rng.choice([8.0, 40.0])),
            "subject_gender": float(i % 2),
            "rh_positive": float(rng.integers(0, 2)),
            "blood_type_o": float((i // 2) % 2),
            "FBC_subject_age": float(rng.uniform(18, 80)),
            "HGB(g/dL)": float(rng.uniform(11, 17)),
        })
    csv = root / f"{split}.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return csv


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    root = tmp_path_factory.mktemp("store")
    rng = np.random.default_rng(0)
    csvs = {s: _write_store(root, n, s, rng) for s, n in [("train", 24), ("val", 12), ("test", 12)]}
    torch.manual_seed(0)
    ckpt = root / "random_encoder.pt"
    torch.save({"model_state_dict": DeepCBCEncoder().state_dict()}, ckpt)
    return root, csvs, ckpt


def _run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def test_released_checkpoint_loads():
    if not RELEASED.exists():
        pytest.skip("released checkpoint not downloaded")
    enc = DeepCBCEncoder()
    enc.load_encoder_checkpoint(RELEASED)
    enc.freeze()
    d2d = [torch.rand(2, config.GRID_SIZE_2D, config.GRID_SIZE_2D) for _ in config.DATASETS_2D]
    d1d = [torch.rand(2, 128) for _ in config.DATASETS_1D]
    with torch.no_grad():
        mu, _ = enc(d2d, d1d)
    assert mu.shape == (2, config.LATENT_DIM)
    assert torch.isfinite(mu).all()


def test_finetune_inference_probe(store):
    root, csvs, ckpt = store
    data = root / "hdf5"
    out = root / "ft" / "ferritin_finetuned.pt"
    common = ["--data-dir", data, "--train-csv", csvs["train"], "--val-csv", csvs["val"],
              "--test-csv", csvs["test"], "--num-workers", "0"]

    _run("scripts/finetune_ferritin.py", "--encoder-checkpoint", ckpt, *common, "--output", out,
         "--epochs", "2", "--head-only-epochs", "1", "--batch-size", "8")
    assert out.exists()
    assert (out.parent / "ferritin_finetuned_test_predictions.csv").exists()
    # the fine-tuned checkpoint loads without unpickling arbitrary objects
    ft = torch.load(out, map_location="cpu", weights_only=True)
    assert {"model_state_dict", "head_state_dict", "metrics"} <= set(ft)

    pred = root / "pred" / "test_predictions.csv"
    _run("scripts/ferritin_inference.py", "--checkpoint", out, "--data-dir", data,
         "--csv", csvs["test"], "--output", pred, "--has-labels", "--num-workers", "0")
    df = pd.read_csv(pred)
    assert len(df) == 12
    assert {"Sample No.", "Prediction Probability", "True Class", "FERR"} <= set(df.columns)
    # inference reproduces the predictions saved at the end of fine-tuning
    saved = pd.read_csv(out.parent / "ferritin_finetuned_test_predictions.csv")
    merged = saved.merge(df, on="Sample No.", suffixes=("_ft", "_inf"))
    np.testing.assert_allclose(merged["Prediction Probability_ft"],
                               merged["Prediction Probability_inf"], atol=1e-5)

    probe_dir = root / "probe"
    _run("scripts/latent_probe.py", "--encoder-checkpoint", ckpt, *common,
         "--output-dir", probe_dir, "--probe", "linear")
    results = json.loads((probe_dir / "latent_probe_linear.json").read_text())
    assert {r["task"] for r in results} == {"sex", "rh", "abo_o", "age"}


def test_encode(store, tmp_path):
    root, csvs, ckpt = store
    data = root / "hdf5"
    # one sample without its histograms and one with an unreadable file
    rows = pd.read_csv(csvs["test"], dtype={"Sample No.": str})
    folders = [Path(get_folder_path(str(data), pd.Timestamp(f"{r['Date']} {r['Time']}").strftime("%Y%m%d_%H%M%S"),
                                    r["Sample No."])) for _, r in rows.iterrows()]
    with h5py.File(folders[1] / "data.h5", "a") as f:
        hist = {k: f[k][()] for k in config.DATASETS_1D}
        for k in config.DATASETS_1D:
            del f[k]
    broken = (folders[2] / "data.h5").read_bytes()
    with h5py.File(folders[2] / "data.h5", "w") as f:  # readable, but its only view has the wrong shape
        f["wdf_fsc_ssc"] = np.zeros(3, dtype=np.float32)
    try:
        out = tmp_path / "latents.csv"
        _run("scripts/encode.py", "--encoder-checkpoint", ckpt, "--data-dir", data, "--csv", csvs["test"],
             "--output", out, "--device", "cpu", "--num-workers", "0", "--batch-size", "4")
    finally:
        with h5py.File(folders[1] / "data.h5", "a") as f:
            for k, v in hist.items():
                f[k] = v
        (folders[2] / "data.h5").write_bytes(broken)
    df = pd.read_csv(out, dtype={"Sample No.": str}, keep_default_na=False)
    assert len(df) == 11 and rows["Sample No."][2] not in set(df["Sample No."])  # unusable sample left out
    lat = [c for c in df.columns if c.startswith("latent_")]
    assert len(lat) == config.LATENT_DIM and np.isfinite(df[lat].to_numpy(float)).all()
    first = df.set_index("Sample No.").loc[rows["Sample No."][1]]
    assert first["Channels Used"] == 11 and first["Missing Channels"] == "plt_raw;rbc_raw"
    assert (df.set_index("Sample No.").drop(rows["Sample No."][1])["Channels Used"] == 13).all()

    # each row holds that sample's latent mean, with missing views masked (batches of 4, one sample left out)
    enc, _ = DeepCBCEncoder.from_checkpoint(ckpt)
    enc.freeze()
    by_id = df.set_index(["Sample No.", "analyser_datetime"])
    for i in (0, 1, 7, 11):
        with h5py.File(folders[i] / "data.h5") as f:
            d2d = [torch.from_numpy(f[k][()]).unsqueeze(0).float() for k in config.DATASETS_2D]
            d1d = [torch.zeros(1, 128) for _ in config.DATASETS_1D] if i == 1 else \
                [torch.from_numpy(f[k][()]).unsqueeze(0).float() for k in config.DATASETS_1D]
        m1d = torch.zeros(1, len(d1d)) if i == 1 else torch.ones(1, len(d1d))
        with torch.no_grad():
            mu, _ = enc(d2d, d1d, torch.ones(1, len(d2d)), m1d)
        when = pd.Timestamp(f"{rows['Date'][i]} {rows['Time'][i]}").strftime("%Y-%m-%d %H:%M:%S")
        row = by_id.loc[(rows["Sample No."][i], when), lat].to_numpy(float)
        np.testing.assert_allclose(row, mu[0].numpy(), rtol=1e-5, atol=1e-5)


def test_released_full_model_matches_encoder():
    if not (RELEASED.exists() and RELEASED_FULL.exists()):
        pytest.skip("released checkpoints not downloaded")
    from deepcbc import DeepCBCVAE
    vae, _ = DeepCBCVAE.from_checkpoint(RELEASED_FULL)
    enc = torch.load(RELEASED, map_location="cpu", weights_only=True)["model_state_dict"]
    full = vae.encoder_state_dict()
    assert set(full) == set(enc)
    assert all(torch.equal(full[k], enc[k]) for k in enc)


def test_pretrain_resume_export_finetune(store, tmp_path):
    root, csvs, _ = store
    data = root / "hdf5"
    cfg = tmp_path / "tiny.yaml"
    # the shipped configuration with a tiny run: no ImageNet download, CPU-friendly
    text = (ROOT / "configs" / "iron_v1.yaml").read_text()
    for key, value in {"batch_size": "4", "max_steps": "3", "compile": "false", "bf16": "false",
                       "pretrained_backbones": "false", "num_workers": "0"}.items():
        text = "\n".join(f"{key}: {value}" if line.split(":")[0] == key else line for line in text.splitlines())
    cfg.write_text(text)
    run = tmp_path / "run"
    common = ["--config", cfg, "--data-dir", data, "--train-csv", csvs["train"], "--val-csv", csvs["val"],
              "--output-dir", run]
    _run("scripts/pretrain.py", *common)
    first = torch.load(run / "checkpoint_latest.pt", map_location="cpu", weights_only=True)
    assert first["global_step"] == 3
    _run("scripts/pretrain.py", *common, "--resume", "--max-steps", "6")
    second = torch.load(run / "checkpoint_latest.pt", map_location="cpu", weights_only=True)
    assert second["global_step"] == 6
    _run("scripts/pretrain.py", *common, "--resume", "--max-steps", "6")  # already at the cap: no update
    third = torch.load(run / "checkpoint_latest.pt", map_location="cpu", weights_only=True)
    assert third["global_step"] == 6
    history = json.loads((run / "metrics_history.json").read_text())
    assert len(history) == 2 and all(np.isfinite(h["val"]["total_loss"]) for h in history)

    enc = tmp_path / "encoder.pt"
    _run("scripts/export_encoder.py", "--checkpoint", run / "checkpoint_latest.pt",
         "--encoder-out", enc, "--full-out", tmp_path / "vae.pt")
    _run("scripts/finetune_ferritin.py", "--encoder-checkpoint", enc, "--data-dir", data,
         "--train-csv", csvs["train"], "--val-csv", csvs["val"], "--test-csv", csvs["test"],
         "--output", tmp_path / "ft.pt", "--epochs", "2", "--batch-size", "8", "--num-workers", "0")
    assert (tmp_path / "ft.pt").exists()


def test_custom_architecture_round_trip(store, tmp_path):
    """A non-default encoder shape survives fine-tuning and inference."""
    root, csvs, _ = store
    data = root / "hdf5"
    enc = DeepCBCEncoder(latent_dim=32, encoder_hidden_dim=256, encoder_num_layers=2)
    ckpt = tmp_path / "custom.pt"
    torch.save({"model_state_dict": enc.state_dict(), "config": enc.config_dict()}, ckpt)
    out = tmp_path / "ft.pt"
    _run("scripts/finetune_ferritin.py", "--encoder-checkpoint", ckpt, "--data-dir", data,
         "--train-csv", csvs["train"], "--val-csv", csvs["val"], "--test-csv", csvs["test"],
         "--output", out, "--epochs", "2", "--batch-size", "8", "--num-workers", "0", "--freeze-cnns")
    pred = tmp_path / "pred.csv"
    _run("scripts/ferritin_inference.py", "--checkpoint", out, "--data-dir", data, "--csv", csvs["test"],
         "--output", pred, "--num-workers", "0")
    df = pd.read_csv(pred)
    assert len(df) == 12 and {"analyser_datetime", "Channels Used"} <= set(df.columns)
    rebuilt, _ = DeepCBCEncoder.from_checkpoint(out)
    assert rebuilt.config_dict() == enc.config_dict()
