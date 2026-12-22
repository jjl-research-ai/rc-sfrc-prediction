"""Read local Zenodo 25509284 v1.1 measurements and check the published holdouts."""
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from rc_sfrc.preprocessing import sha

RC_FILE = "RC_Shear_Database_Public_v1.1.xlsx"
SFRC_FILE = "SFRC_Shear_Database_Public_v1.1.xlsx"
FOLDS = "RC_fold_assignments.csv"
ROLES = "outer_and_inner_assignments.csv"
SEEDS = "split_seed_schedule.csv"
# Digests of the five original, uncompressed files. No scores or predictions.
DIGESTS = {
    RC_FILE: "bc98ae00118703d9d11e7f97ed6edf6256f1fd3e2d5a8c54f58227f46bbc7a65",
    SFRC_FILE: "278c55d247f544a4731678afdfcb609d9fbe81d58d23e3baab573e6e65da72cc",
    FOLDS: "70033b3b0ea6e6cffbff88ac183dbd7048140bb5190a0eec143792a71cf65c43",
    ROLES: "1234c888cf8823b63af4d0a254e91c71138144d7de6db9117e92af8066f4aacd",
    SEEDS: "e305f0dc33d14eacd9dbb7b3eff41e10cbe37124d110a65d8c9bd736f0167c2c",
}


def verify_files(folder: Path):
    for name, expected in DIGESTS.items():
        if sha(folder / name) != expected:
            raise ValueError(f"Content differs from Zenodo 25509284 v1.1: {name}. "
                             "Use the original files or run with your own --rc and --sfrc tables.")


def measurements(folder: Path):
    """Keep the workbook order. Study labels for evaluation and deployment differ."""
    workbook = load_workbook(folder / SFRC_FILE, read_only=True, data_only=True)
    try:
        rows = iter(workbook["Data"].values)
        names = next(rows)
        frame = pd.DataFrame.from_records(rows, columns=names)
    finally:
        workbook.close()
    frame = frame.rename(columns={"Lf_over_Df_reported": "AR"})
    studies = pd.read_csv(folder / ROLES, usecols=["Record_ID", "Study_Key"],
                          dtype=str, keep_default_na=False).drop_duplicates()
    if (not frame.Record_ID.is_unique or not studies.Record_ID.is_unique
            or set(frame.Record_ID) != set(studies.Record_ID)):
        raise ValueError("Identifiers in the SFRC workbook and the split ledger disagree.")
    frame["Study_Key"] = frame.Record_ID.map(studies.set_index("Record_ID").Study_Key)
    labels = frame[["Study_Key", "Reference_ID"]].drop_duplicates()
    if (labels.isna().any().any() or len(labels) != 27 or len(frame) != 227
            or not labels.Study_Key.is_unique or not labels.Reference_ID.is_unique):
        raise ValueError("Expected 227 beams and a one-to-one mapping between the 27 study labels.")
    # Use the same string representation as a direct CSV export, preserving blank cells.
    return frame.map(lambda x: "" if pd.isna(x) else str(x).strip())


def verify_schedule(folder: Path, tables: Path):
    """Check the complete independent evaluation before marking a run complete."""
    keys = ["split_mode", "repeat", "availability"]
    for original, generated, index in [(SEEDS, SEEDS, keys),
                                        (ROLES, ROLES + ".gz", keys + ["Record_ID"])]:
        def read(path):
            return pd.read_csv(path, keep_default_na=False).set_index(index, verify_integrity=True).sort_index()
        if not read(folder / original).equals(read(tables / generated)):
            raise ValueError(f"The generated evaluation differs from {original}.")
