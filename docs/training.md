# Training and evaluation

All scripts take `--data-dir` and CSV paths (see [data.md](data.md)); run any
of them with `--help` for every option. `--dataset-frac 0.05` gives a quick
trial run.

## Pretraining

`scripts/pretrain.py` trains the full model (encoder + per-channel decoders)
from scratch on unlabelled samples. `configs/iron_v1.yaml` is the configuration
the v1.0.0 weights were trained with; options on the command line
(`--batch-size`, `--max-steps`, `--max-epochs`, `--dataset-frac`,
`--no-compile`, `--wandb-project`) override it. `scripts/export_encoder.py`
extracts the encoder (and optionally the full model) from a checkpoint.

- **Objective.** A beta-VAE loss: per-channel mean squared reconstruction error,
  each channel weighted to balance their scales and masked where the channel is
  missing, plus a KL term whose weight rises linearly over the first
  `kl_anneal_epochs`.
- **Missing channels.** During training each input channel is dropped for a
  whole batch with probability `channel_dropout`.
- **Optimisation.** AdamW; the learning rate warms up linearly and then decays
  exponentially to `min_lr`; bfloat16 autocast, gradient clipping and optional
  `torch.compile`.
- **Checkpoints.** After every epoch the model is evaluated on the validation
  split, and `checkpoint_latest.pt`, `checkpoint_best.pt` and
  `metrics_history.json` are written. The best checkpoint is chosen on the
  validation loss, computed with the KL weight of that epoch.
- **Resuming.** `--resume` continues from the last completed epoch; the order of
  the remaining training batches then differs from an uninterrupted run.

## Fine-tuning for iron deficiency

`scripts/finetune_ferritin.py` attaches a linear head to the latent mean. It
trains the head with the encoder frozen (`--head-only-epochs`, default 1), then
all layers jointly with an exponentially decaying learning rate. Samples with
ferritin below the threshold (`--ferr-threshold`, default 15 ug/L) are
oversampled 2.5x (`--pos-oversample`). The epoch with the best validation AUROC
is kept and evaluated on the test split.

Outputs: the fine-tuned checkpoint (encoder + head + architecture), per-sample
`<output>_{val,test}_predictions.csv`, and a JSON file with the settings and
metrics. Useful options: `--freeze-cnns` (train only the encoder MLP and head
in the second stage), `--channels-to-zero ret pltf` (for exports without those
channels) and `--amp` (bfloat16 on CUDA).

## Inference

`scripts/ferritin_inference.py` applies a fine-tuned checkpoint to a cohort and
writes one row per measurement (`Sample No.`, `analyser_datetime`, number of
input channels used, predicted class and probability). Measurements without any
usable input channel get no prediction. With `--has-labels` (the CSV has
`FERR`) only labelled samples are kept and the metrics are reported.

## Latent representations

`scripts/encode.py` encodes every sample in a CSV (by default the store's
`samples.csv`) with the frozen encoder in float32, on CUDA, Apple MPS or CPU,
and writes one row per sample: `Sample No.`, `analyser_datetime`,
`Channels Used` (the number of input views used), `Missing Channels` (the views
not used, separated by `;`) and the latent mean (`latent_0` ... `latent_255` for
the released encoder). Missing views are masked out; samples with no usable view
are left out.

## Latent probes

`scripts/latent_probe.py` freezes the encoder, standardises the latents on the
training split and fits one probe per task: sex, RhD (positive vs negative), ABO
(O vs A/B/AB) and age. `--probe linear` (default; logistic or ridge regression)
or `--probe mlp` (hidden layers of 512 and 128 units). Classification reports
AUROC and balanced accuracy, regression R² and MAE. `--save-latents` also writes
the latents to `.npz`.
