"""Shared RC input conventions for the two training entry points."""

import csv
import io
import zipfile

RC_STRESS_DIGITS = 12


def rc_headers(header):
    """Accept the v1.1 Data sheet or its CSV export without manual renaming."""
    if "fc_prime_MPa" not in header:
        return header
    aliases = {"fc_prime_MPa": "fc_MPa"}
    if "Study_Key" not in header:
        aliases["Reference_ID"] = "Study_Key"
    return [aliases.get(name, name) for name in header]


def workbook_csv(blob):
    """Export the RC Data sheet in worksheet order, without Excel display rounding."""
    from openpyxl import load_workbook

    try:
        book = load_workbook(io.BytesIO(blob), read_only=True, data_only=True)
    except zipfile.BadZipFile as exc:
        raise ValueError("Expected an RC .xlsx workbook.") from exc
    try:
        if "Data" not in book.sheetnames:
            raise ValueError("The RC workbook needs a sheet named Data.")
        rows = iter(book["Data"].values)
        header = [str(x).strip() if x is not None else "" for x in next(rows, ())]
        if not header or not all(header):
            raise ValueError("The RC Data sheet needs nonempty column names.")
        stream = io.StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(rc_headers(header))
        writer.writerows(row for row in rows if any(x is not None for x in row))
        return stream.getvalue().encode("utf-8")
    finally:
        book.close()


def derived_rc_stress(vu, width, depth):
    """Match the recorded RC response precision before any split, fit or score."""
    stress = 1000.0 * vu / (width.astype(float) * depth)
    spec = f".{RC_STRESS_DIGITS}g"
    return stress.map(lambda value: float(format(value, spec)))
