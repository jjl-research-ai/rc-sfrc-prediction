"""Strict CSV input and spreadsheet-safe CSV export."""
import csv
import io
from pathlib import Path
import pandas as pd

MAX_ROWS = 5000
MAX_BYTES = 2 * 1024 * 1024


def read_input_csv(data):
    if isinstance(data, bytes):
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as ex:
            raise ValueError("Save the input as CSV UTF-8.") from ex
    else:
        text = str(data).lstrip("\ufeff")
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise ValueError("CSV input exceeds the 2 MiB limit.")
    try:
        rows = list(csv.reader(io.StringIO(text), strict=True))
    except csv.Error as ex:
        raise ValueError(f"Invalid CSV: {ex}") from ex
    rows = [row for row in rows if row]
    if len(rows) < 2:
        raise ValueError("CSV must contain a header and at least one data row.")
    header = [value.strip() for value in rows[0]]
    if any(not value for value in header) or len(set(header)) != len(header):
        raise ValueError("CSV headers must be nonempty and unique.")
    if len(rows) - 1 > MAX_ROWS:
        raise ValueError(f"At most {MAX_ROWS} rows are accepted per batch.")
    for i, row in enumerate(rows[1:], 1):
        if len(row) != len(header):
            raise ValueError(f"Data row {i} has {len(row)} cells; expected {len(header)}.")
    return pd.DataFrame(rows[1:], columns=header)


def prediction_csv(frame):
    safe = frame.copy()
    for name in safe.select_dtypes(include=["object", "string"]).columns:
        safe[name] = safe[name].map(lambda x: "'" + x if isinstance(x, str) and x.lstrip().startswith(("=", "+", "-", "@")) else x)
    return safe.to_csv(index=False, lineterminator="\n")


def write_predictions(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(prediction_csv(frame), encoding="utf-8-sig")
