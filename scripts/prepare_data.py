#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2025-2026 Simon Deltadahl
"""Convert Sysmex XN raw exports into the HDF5 sample store used by DeepCBC.

Each export folder contains either an ``SCT/`` folder with the per-channel
event CSVs (the default) or, with ``--input-format fcs``, the per-channel FCS
files in any folder layout; plus, optionally, an ``OutputData.csv`` with the
impedance histograms (see ``docs/data.md`` and ``deepcbc/preprocess.py`` for
the formats and the exact transformations). Several export folders can be
written into the same store. The resulting ``<output-dir>/samples.csv`` lists
every sample with its ``Sample No.`` and ``analyser_datetime``; add your target
columns to it (or to a copy per split) to use it with the other scripts.

Examples
--------
    python scripts/prepare_data.py --export-dir /data/XN_export_1 /data/XN_export_2 \
        --output-dir /data/hdf5_store --workers 8
    python scripts/prepare_data.py --input-format fcs --export-dir /data/fcs_export \
        --output-dir /data/hdf5_store
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from deepcbc.preprocess import prepare_store


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export-dir", nargs="+", required=True, help="Sysmex XN export folder(s)")
    p.add_argument("--output-dir", required=True, help="Root of the HDF5 sample store to write")
    p.add_argument("--input-format", choices=["sct", "fcs"], default="sct",
                   help="Event files: SCT CSVs (default) or FCS files, searched for in the whole export folder")
    p.add_argument("--sct-subdir", default="SCT", help="Folder with the event CSVs inside each export")
    p.add_argument("--output-data", default="OutputData.csv", help="Measurement table inside each export")
    p.add_argument("--workers", type=int, default=1, help="Parallel processes")
    p.add_argument("--overwrite", action="store_true", help="Rewrite samples that already have a data.h5")
    p.add_argument("--partial-sample-match", action="store_true",
                   help="Also match OutputData rows whose sample number only partly matches "
                        "(for tables that format sample numbers differently); exact matches still win")
    args = p.parse_args()
    for export in args.export_dir:
        prepare_store(export, args.output_dir, sct_subdir=args.sct_subdir, output_data=args.output_data,
                      workers=args.workers, overwrite=args.overwrite, partial_match=args.partial_sample_match,
                      input_format=args.input_format)


if __name__ == "__main__":
    main()
