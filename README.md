# DeepCBC

DeepCBC is a model of the raw data behind a complete blood count (CBC): the
Sysmex XN flow-cytometry scattergrams and impedance histograms. It is
pretrained without labels as a variational autoencoder, and its encoder maps
each sample to a 256-dimensional latent representation that can be fine-tuned
for a clinical task or probed directly.

This repository accompanies the article *A foundation model for blood enables
non-anaemic iron deficiency detection using complete blood count data*
(Nature Communications); version v1.0.0 is the one released with it. The
analysis code for the article is in
[bloodcounts/iron-deficiency-cbc](https://github.com/bloodcounts/iron-deficiency-cbc).
Changes between versions are listed in [`CHANGELOG.md`](CHANGELOG.md).

| | |
|---|---|
| `deepcbc/` | model, data conversion and loading, pretraining, metrics |
| `scripts/` | command-line tools (below) |
| `configs/iron_v1.yaml` | pretraining configuration of the v1.0.0 weights |
| `docs/` | [data format and conversion](docs/data.md), [training and evaluation](docs/training.md) |
| `tests/` | end-to-end tests on synthetic data |

## Installation

```bash
git clone --branch v1.1.0 https://github.com/bloodcounts/DeepCBC-release.git && cd DeepCBC-release
uv sync          # or: pip install -e .
```

Python 3.10 or newer and PyTorch 2.6 or newer (tested with 2.6 and 2.15). A GPU
is needed for pretraining and recommended for fine-tuning.

## Pretrained weights

Attached to the [v1.0.0 release](https://github.com/bloodcounts/DeepCBC-release/releases/tag/v1.0.0)
and unchanged since (checksums in [`checkpoints/README.md`](checkpoints/README.md)):

| File | Contents | Size |
|---|---|---|
| `deepcbc_encoder.pt` | encoder: the starting point for fine-tuning and probing | 203 MB |
| `deepcbc_vae.pt` | full model (the same encoder plus the decoders) | 323 MB |

```bash
for f in deepcbc_encoder.pt deepcbc_vae.pt; do
  curl -L -o checkpoints/$f https://github.com/bloodcounts/DeepCBC-release/releases/download/v1.0.0/$f
done
```

## Quick start

```python
import torch
from deepcbc import DeepCBCEncoder, config

enc, _ = DeepCBCEncoder.from_checkpoint("checkpoints/deepcbc_encoder.pt")
enc.freeze()

# one tensor per channel, in the order of config.DATASETS_2D / config.DATASETS_1D
densities_2d = [torch.zeros(4, 128, 128) for _ in config.DATASETS_2D]
densities_1d = [torch.zeros(4, 128) for _ in config.DATASETS_1D]
with torch.no_grad():
    z, _ = enc(densities_2d, densities_1d)   # [batch, 256] latent representation
```

Missing channels can be passed as zeros with a channel mask (`channel_mask_2d`,
`channel_mask_1d`; 1 = present, 0 = missing).

## Usage

Convert Sysmex XN exports (an `SCT/` folder of event lists plus
`OutputData.csv`) into the HDF5 store the scripts read; it also writes a
`samples.csv` to which you add your target columns. See [docs/data.md](docs/data.md).

```bash
uv run python scripts/prepare_data.py --export-dir /data/XN_export --output-dir /data/hdf5_store
```

For exports of FCS files instead of `SCT/`, add `--input-format fcs`; see
[docs/data.md](docs/data.md#fcs-exports) for which inputs FCS files contain.

Write the latent representation of every sample to a CSV:

```bash
uv run python scripts/encode.py --encoder-checkpoint checkpoints/deepcbc_encoder.pt \
    --data-dir /data/hdf5_store --output results/latents.csv
```

Fine-tune for iron deficiency (ferritin < 15 ug/L), then apply the fine-tuned
model to a new cohort:

```bash
uv run python scripts/finetune_ferritin.py --encoder-checkpoint checkpoints/deepcbc_encoder.pt \
    --data-dir /data/hdf5_store --train-csv train.csv --val-csv val.csv --test-csv test.csv \
    --output checkpoints/ferritin_finetuned.pt
uv run python scripts/ferritin_inference.py --checkpoint checkpoints/ferritin_finetuned.pt \
    --data-dir /data/hdf5_store --csv cohort.csv --output results/predictions.csv
```

Probe the frozen latent for sex, RhD, ABO and age:

```bash
uv run python scripts/latent_probe.py --encoder-checkpoint checkpoints/deepcbc_encoder.pt \
    --data-dir /data/hdf5_store --train-csv train.csv --val-csv val.csv --test-csv test.csv
```

Pretrain from scratch with the v1.0.0 configuration and export the encoder:

```bash
uv run python scripts/pretrain.py --config configs/iron_v1.yaml \
    --data-dir /data/hdf5_store --train-csv train.csv --val-csv val.csv --output-dir runs/iron_v1
uv run python scripts/export_encoder.py --checkpoint runs/iron_v1/checkpoint_best.pt \
    --encoder-out checkpoints/my_encoder.pt
```

Details of each step and all options: [docs/training.md](docs/training.md).
`uv run pytest` runs every script end to end on synthetic data.

## Data availability

The participant data from the INTERVAL, COMPARE and STRIDES blood donor studies
are access-controlled and not included. Applications are made to the Blood
Donor Studies Data Access Committee; see the article's Data Availability
statement.

## License

The code is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE)
and the model weights under [CC BY-NC 4.0](LICENSE-WEIGHTS). Research, teaching
and other noncommercial use, including by universities, hospitals and other
public research or health organisations, is permitted; commercial use is not.
Copyright (c) 2025-2026 Simon Deltadahl.

## Citation

Please cite the article (reference to be added on publication) and this
software release ([`CITATION.cff`](CITATION.cff)).
