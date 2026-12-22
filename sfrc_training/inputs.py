"""Read raw beam measurements, derive missing quantities and align RC folds."""

import csv
import io
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from rc_sfrc.prediction import prepare_sfrc, validate_base
from rc_sfrc.preprocessing import BASE, TENSILE
from rc_training.rc_inputs import derived_rc_stress, rc_headers, workbook_csv

TARGETS = ("Vu_kN", "tau_u_MPa")


def _read(path, *, rc=False):
    """Keep identifiers as text, including leading zeros and literal 'NA' labels."""
    path = Path(path)
    try:
        if rc and path.suffix.lower() == ".xlsx":
            stream = io.StringIO(workbook_csv(path.read_bytes()).decode("utf-8"), newline="")
        else:
            stream = path.open("r", encoding="utf-8-sig", newline="")
        with stream as f:
            reader = csv.reader(f, strict=True)
            header = [h.strip() for h in next(reader, [])]
            if rc:
                header = rc_headers(header)
            if not header or not all(header) or len(set(header)) != len(header):
                raise ValueError("CSV requires a header with unique, nonempty column names.")
            if len(header) == 1 and (";" in header[0] or "\t" in header[0]):
                raise ValueError("Use a comma as the field separator and a decimal point for numbers.")
            rows = []
            for row in reader:
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError(f"CSV line {reader.line_num} has {len(row)} fields, expected {len(header)}.")
                rows.append([v.strip() for v in row])
    except UnicodeDecodeError as exc:
        raise ValueError("Save the spreadsheet as a UTF-8 comma-separated CSV file.") from exc
    except csv.Error as exc:
        raise ValueError(f"Invalid CSV quoting or field at line {reader.line_num}.") from exc
    if not rows:
        raise ValueError("CSV has no data rows.")
    df = pd.DataFrame(rows, columns=header)
    if "Record_ID" in df and (df.Record_ID.eq("").any() or df.Record_ID.duplicated().any()):
        raise ValueError("Record_ID must be unique and nonempty in every row.")
    if "Study_Key" in df and df.Study_Key.eq("").all():
        df.drop(columns="Study_Key", inplace=True)
    if "Study_Key" in df and df.Study_Key.eq("").any():
        raise ValueError("Complete Study_Key for every row or omit the column.")
    return df


def _positive(df, name):
    """A blank may be derived later. Other values must be finite and positive."""
    if name not in df:
        return pd.Series(np.nan, index=df.index)
    raw = df[name]
    values = pd.to_numeric(raw, errors="coerce").astype(float)
    bad = raw.ne("") & (~np.isfinite(values) | (values <= 0))
    if bad.any():
        raise ValueError(f"{name} must be a positive number at data row {bad.idxmax() + 1}.")
    return values


def _aspect_ratio(raw):
    ar = _positive(raw, "AR")
    missing = ar.isna()
    if missing.any():
        subset = raw.loc[missing]
        ar.loc[missing] = _positive(subset, "Lf_mm") / _positive(subset, "Df_mm")
        if ar.isna().any():
            raise ValueError("Provide AR or both Lf_mm and Df_mm for each SFRC specimen.")
    return ar


def _restore_measurements(raw):
    """Retain the measured/derived distinction when a prepared SFRC table is reused."""
    for name in TENSILE:
        previous = None
        for flag in (name.split("_")[0] + "_observed", name + "_observed"):
            if flag not in raw:
                continue
            observed = raw[flag].str.lower().map({"true": True, "false": False, "1": True, "0": False})
            if observed.isna().any():
                raise ValueError(f"{flag} must contain True, False, 1 or 0 in every row.")
            if previous is not None and not observed.equals(previous):
                raise ValueError(f"Conflicting observation flags for {name}.")
            if observed.any() and (name not in raw or raw.loc[observed, name].eq("").any()):
                raise ValueError(f"{flag} marks a missing {name} value as measured.")
            if name in raw:
                raw.loc[~observed, name] = ""
            previous = observed


def _targets(df, raw, domain):
    vu, tau = (_positive(raw, name) for name in TARGETS)
    missing = vu.isna() & tau.isna()
    if missing.any():
        raise ValueError(f"Provide Vu_kN or tau_u_MPa at data row {missing.idxmax() + 1}.")
    scale = df.b_mm * df.d_mm / 1000.0
    computed = vu / scale
    # Allow for independently rounded stresses. This is a warning, never a filter.
    discrepancy = vu.notna() & tau.notna() & ~np.isclose(tau, computed, rtol=0.01, atol=0.01)
    if discrepancy.any():
        warnings.warn(
            f"{int(discrepancy.sum())} row(s) have tau_u_MPa differing from 1000*Vu_kN/(b_mm*d_mm) "
            "by more than 1% plus 0.01 MPa. Check the units. Both supplied values were retained.",
            UserWarning, stacklevel=3,
        )
    df["Vu_kN"] = vu.fillna(tau * scale)
    if domain == "RC":
        computed = derived_rc_stress(vu, df.b_mm, df.d_mm)
    df["tau_u_MPa"] = tau.fillna(computed)
    values = df[list(TARGETS)].to_numpy()
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Derived targets must be positive and finite. Check b_mm, d_mm and response units.")


def _sfrc_precision(raw):
    """Derive the missing response before the 12-significant-digit export.

    Keep identifier spelling, flags, blanks and measurement origins. Secondary
    features such as RI and the two estimated strengths are computed afterwards.
    """
    names = [*BASE, "Vf_pct", "AR", *TENSILE, *TARGETS]
    numeric = {}
    for name in names:
        if name not in raw:
            if name not in TARGETS:
                continue
            raw[name] = ""
        try:
            numeric[name] = raw[name].mask(raw[name].eq(""), np.nan).astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} contains a nonnumeric value.") from exc
    if "b_mm" in numeric and "d_mm" in numeric:
        area = numeric["b_mm"] * numeric["d_mm"]
        vu, tau = (numeric[name] for name in TARGETS)
        numeric["tau_u_MPa"] = tau.where(raw.tau_u_MPa.ne(""), 1000.0 * vu / area)
        numeric["Vu_kN"] = vu.where(raw.Vu_kN.ne(""), tau * area / 1000.0)
    for name, values in numeric.items():
        if (raw[name].ne("") & values.isna()).any():
            raise ValueError(f"Nonfinite {name} supplied.")
        raw[name] = values.map(lambda x: "" if pd.isna(x) else format(x, ".12g"))


def read_frozen(path):
    """Reproduce the CSV read between feature generation and SFRC training."""
    return pd.read_csv(path, dtype={"Record_ID": str, "Study_Key": str}, keep_default_na=False)


def read_beams(path: Path, domain: str, *, measurements=None) -> pd.DataFrame:
    """Return validated measurements, IDs and both targets in the original row order."""
    if domain not in ("RC", "SFRC"):
        raise ValueError("Choose RC or SFRC.")
    try:
        raw = _read(path, rc=domain == "RC") if measurements is None else measurements.copy()
        if "domain" in raw:
            allowed = {"RC"} if domain == "RC" else {"SFRC", "GROUP1", "GROUP2"}
            if not raw.domain.str.upper().isin(allowed).all():
                raise ValueError(f"Check the domain column. Expected {domain} specimens.")
        if domain == "RC" and "Vf_pct" in raw:
            fiber = pd.to_numeric(raw.Vf_pct, errors="coerce")
            if (raw.Vf_pct.ne("") & fiber.ne(0)).any():
                raise ValueError("RC input must have zero or blank Vf_pct. Check the source table.")
        if "Record_ID" not in raw:
            raw["Record_ID"] = [f"{domain}-{i:04d}" for i in range(1, len(raw) + 1)]
        # Ignore cached predictions, reference equations, user-provided RI and other metadata.
        names = ["Record_ID", "Study_Key", *BASE]
        if domain == "SFRC":
            _restore_measurements(raw)
            raw["AR"] = _aspect_ratio(raw)
            _sfrc_precision(raw)
            names.extend(["Vf_pct", "AR", *TENSILE])
        features = raw[[name for name in names if name in raw]]
        df = prepare_sfrc(features, "Group2") if domain == "SFRC" else validate_base(features)
        _targets(df, raw, domain)
        return df
    except ValueError as exc:
        raise ValueError(f"{domain} input ({Path(path).name}): {exc}") from exc


def rc_folds(df: pd.DataFrame, folds_path=None, seed=20261017) -> pd.DataFrame:
    """Use the provided assignment by ID or create five shuffled specimen folds."""
    if len(df) < 10:
        raise ValueError("Five-fold RC selection needs at least 10 rows for two validation values per fold.")
    out = df[["Record_ID"] + (["Study_Key"] if "Study_Key" in df else [])].copy().reset_index(drop=True)
    if folds_path is None:
        labels = np.empty(len(df), dtype=int)
        splitter = KFold(n_splits=5, shuffle=True, random_state=seed)
        for k, (_, valid) in enumerate(splitter.split(df)):
            labels[valid] = k
    else:
        ledger = _read(folds_path)
        if not {"Record_ID", "fold"}.issubset(ledger):
            raise ValueError("The RC fold table requires Record_ID and fold columns.")
        if set(ledger.Record_ID) != set(out.Record_ID):
            raise ValueError("The RC table and fold table must cover exactly the same Record_ID values.")
        aligned = ledger.set_index("Record_ID").loc[out.Record_ID].reset_index()
        if "Study_Key" in aligned:
            if "Study_Key" in out and not aligned.Study_Key.eq(out.Study_Key).all():
                raise ValueError("The RC data and fold table disagree on Study_Key for at least one Record_ID.")
            out["Study_Key"] = aligned.Study_Key
        labels = pd.to_numeric(aligned.fold, errors="coerce").to_numpy()
        if set(labels) != set(range(5)):
            raise ValueError("RC fold must contain all five integer labels 0 through 4.")
    out["fold"] = labels.astype(int)
    for k in range(5):
        for target in TARGETS:
            if df.loc[labels == k, target].nunique() < 2:
                raise ValueError(f"RC fold {k} needs at least two distinct {target} values to compute CEI.")
    return out
