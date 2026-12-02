# Data

## Input channels

Each sample has eleven 2D scattergrams (128 x 128) and two 1D histograms (128 bins):

| Sysmex channel | Views |
|---|---|
| WDF | FSC-SFL, FSC-SSC, SSC-SFL (2D) |
| WNR | FSC-SFL, FSC-SSC, SSC-SFL (2D) |
| PLT-F | FSC-SFL, FSC-SSC, SSC-SFL (2D) |
| RET | FSC vs SFL×2, log-FSC vs SFL (2D) |
| Impedance | PLT histogram, RBC histogram (1D) |

The dataset names are listed in `deepcbc/config.py`. Missing channels are
allowed: the model masks them out.

## HDF5 store

One HDF5 file per measurement, with one dataset per view:

```
<data_dir>/<YYYY>/<MM>/<DD>/<YYYYMMDD_HHMMSS>_<Sample No.>/data.h5
```

The scripts read a CSV per split with `Sample No.` and either
`analyser_datetime` (`YYYY-MM-DD HH:MM:SS`) or `Date` (`YYYY/MM/DD` or
`YYYY-MM-DD`) plus `Time` (`HH:MM:SS`), and the targets a script needs:

| Script | Columns |
|---|---|
| `finetune_ferritin.py`, `ferritin_inference.py --has-labels` | `FERR` (ferritin, ug/L) |
| `latent_probe.py` | `subject_gender`, `rh_positive`, `blood_type_o` (0/1), `FBC_subject_age` (years) |

Rows without an HDF5 file are skipped. The fine-tuning and probing scripts also
skip samples with no usable input channel.

## Converting Sysmex XN exports

`scripts/prepare_data.py` (code in `deepcbc/preprocess.py`) builds the store
from Sysmex XN export folders. Each folder needs the event files, as SCT CSVs
or as FCS files (below), and, for the impedance histograms, `OutputData.csv`:

- `SCT/`: one event-list CSV per measurement and flow channel (columns such as
  `FSC`, `SSC`, `SFL`, `FSClog`, `SFLx2`), named
  `WDF_[...][...][YYYYMMDD_HHMMSS][SampleNo]....csv` or
  `wdf_..._YYYYMMDD_HHMMSS_SampleNo....csv`. Files with a `(1)`, `(2)`, ... or
  `_1_` suffix hold further parts of the same measurement and are combined.
- `OutputData.csv`: one row per measurement with `Sample No.`, `AnalyzeDate`,
  `AnalyzeTime` and the impedance histograms `PLT_RAW_000`...`PLT_RAW_127` and
  `RBC_RAW_000`...`RBC_RAW_127`. Without it, the histograms are not written.

**2D views.** A 128 x 128 histogram of the events over [0, 255] on both axes,
divided by a channel scale (25 for WDF, WNR and PLT-F; 750 for RET FSC-SFL×2;
2500 for RET log-FSC-SFL), transformed as `(log(h + 1e-5) + 10) / 10` and
standardised with mean 0.485 and standard deviation 0.229. A view with no event
inside the range is left out.

**1D histograms.** Taken from the `OutputData.csv` row with the same
`Sample No.` analysed within one hour of the measurement, divided by 190 (PLT)
and 4500 (RBC). If several rows qualify, the closest in time is used (rows with
empty histograms lose ties of up to 10 seconds). If the table formats sample
numbers differently from the event-file names, `--partial-sample-match` also
accepts rows whose number contains, or has the same digits as, the
measurement's; an exact match still wins. The script reports how many samples
were matched exactly, partially or not at all.

Views are stored as float16. `<output-dir>/samples.csv` lists every converted
measurement with its `Sample No.` and `analyser_datetime`; converting further
exports into the same store adds rows and leaves existing rows, including
columns you added, unchanged. A measurement already in the store is skipped;
with `--overwrite` its file is rebuilt from the new export alone (and removed,
with its row, if nothing in the new export can be read). A view that is not
written (for example a channel that was not run) is treated as missing by the
model.

### FCS exports

With `--input-format fcs` the script reads list-mode FCS files instead of
`SCT/`: one file per measurement and flow channel, anywhere below the export
folder, with the channel as the last bracketed field of the file name
(`...[WDF].fcs`, `[WNR]`, `[PLT-F]`, `[RET]`) or as its prefix (`WDF_....fcs`);
WPC files are ignored. Each file holds every event of its measurement; further
copies of a file are not combined (the first readable one is used). The sample number and analysis time are
taken from the file's keywords (`$FIL`, else `$SMNO` with `$DATE` and
`$BTIM`/`$ETIM`), else from the file name, so a measurement gets the same
folder in the store as from its SCT export. In RET files, `SFL` (0-511) is the
SFL×2 signal and `SFL_EXT` the SFL signal. The views are computed exactly as
for SCT input.

FCS files contain neither the RET log-FSC parameter nor the PLT and RBC
impedance histograms. The RET log-FSC view is therefore not written, and the
histograms are written only if the export folder also has an `OutputData.csv`.
Empty files (channels that were not run) and files whose keywords cannot be read
are skipped and counted in the output; a file whose events cannot be read is
reported, and the channel is treated as missing unless another copy can be read.

## Sample tables used for pretraining

We used fixed train, validation and test sample lists, with every sample in
exactly one split. Before splitting we removed duplicate rows,
quality-control and calibration runs, and measurements flagged by the analyser
for turbidity or haemoglobin interference, RBC agglutination or platelet
clumps (the `IP SUS` flags in `XN_SAMPLE.csv`). Samples without a haemoglobin
value were left out (`require_columns` in the configuration).
