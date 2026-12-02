"""Gate a submission file against sample_submission before spending a slot.

Usage:
  python3 scripts/check_submission.py sample_submission.csv submission.csv [--id-col id]
         [--bounds 0 1] [--baseline previous_submission.csv]

Checks: identical header (names and order), equal row count, same id set, same id order
(warning only), no duplicate ids, no empty/NaN/inf cells, numeric columns stay numeric,
optional value bounds, and, with --baseline, how many predictions changed (a candidate
identical to BEST_KNOWN wastes a slot; one that changes everything deserves suspicion).
Prints SHA-256 for the ledger. Exit code 0 = PASS, 1 = FAIL. Stdlib only; streams rows.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import sys

BAD = {"", "nan", "NaN", "NAN", "null", "None", "inf", "-inf", "Infinity", "-Infinity"}


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: str, id_col: str | None):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            raise SystemExit(f"FAIL: {path} is empty")
        key = header.index(id_col) if id_col and id_col in header else 0
        rows = [row for row in reader]
    return header, key, rows


def is_number(text: str) -> bool:
    try:
        value = float(text)
    except ValueError:
        return False
    return not (math.isnan(value) or math.isinf(value))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sample")
    parser.add_argument("candidate")
    parser.add_argument("--id-col")
    parser.add_argument("--bounds", nargs=2, type=float, metavar=("LOW", "HIGH"))
    parser.add_argument("--baseline", help="previous submission (e.g. BEST_KNOWN) to diff against")
    args = parser.parse_args()

    failures, warnings = [], []
    s_header, s_key, s_rows = load(args.sample, args.id_col)
    c_header, c_key, c_rows = load(args.candidate, args.id_col)

    if c_header != s_header:
        failures.append(f"header differs: sample {s_header} vs candidate {c_header}")
    if len(c_rows) != len(s_rows):
        failures.append(f"row count differs: sample {len(s_rows)} vs candidate {len(c_rows)}")

    s_ids = [r[s_key] for r in s_rows if r]
    c_ids = [r[c_key] for r in c_rows if r]
    if len(set(c_ids)) != len(c_ids):
        failures.append(f"duplicate ids: {len(c_ids) - len(set(c_ids))}")
    missing, extra = set(s_ids) - set(c_ids), set(c_ids) - set(s_ids)
    if missing or extra:
        failures.append(f"id set differs: {len(missing)} missing, {len(extra)} unexpected (e.g. {sorted(missing or extra)[:3]})")
    elif s_ids != c_ids:
        warnings.append("ids are in a different order than sample_submission (usually accepted, but check the rules)")

    numeric_cols = [
        i for i in range(len(s_header))
        if i != s_key and s_rows and all(is_number(r[i]) for r in s_rows[:200] if len(r) > i)
    ]
    bad_cells, ragged, non_numeric, out_of_bounds = 0, 0, 0, 0
    lows = {i: math.inf for i in numeric_cols}
    highs = {i: -math.inf for i in numeric_cols}
    for row in c_rows:
        if len(row) != len(c_header):
            ragged += 1
            continue
        for i, cell in enumerate(row):
            if cell.strip() in BAD:
                bad_cells += 1
            elif i in numeric_cols:
                if not is_number(cell):
                    non_numeric += 1
                    continue
                value = float(cell)
                lows[i], highs[i] = min(lows[i], value), max(highs[i], value)
                if args.bounds and not (args.bounds[0] <= value <= args.bounds[1]):
                    out_of_bounds += 1
    if ragged:
        failures.append(f"{ragged} rows with the wrong number of columns")
    if bad_cells:
        failures.append(f"{bad_cells} empty/NaN/inf cells")
    if non_numeric:
        failures.append(f"{non_numeric} non-numeric values in numeric columns")
    if out_of_bounds:
        failures.append(f"{out_of_bounds} values outside {args.bounds}")
    for i in numeric_cols:
        if lows[i] != math.inf:
            print(f"  column {c_header[i]!r}: min {lows[i]:.6g}, max {highs[i]:.6g}")

    if args.baseline:
        b_header, b_key, b_rows = load(args.baseline, args.id_col)
        base = {r[b_key]: r for r in b_rows if r}
        changed = sum(1 for r in c_rows if r and base.get(r[c_key]) != r)
        share = changed / max(1, len(c_rows))
        print(f"  vs baseline: {changed} of {len(c_rows)} rows differ ({share:.1%})")
        if changed == 0:
            failures.append("identical to the baseline: a submission would measure nothing")
        elif share > 0.9:
            warnings.append("over 90% of rows differ from the baseline: confirm this is a new lineage, not a broken join or shifted ids")

    print(f"  sha256: {sha256(args.candidate)}")
    print(f"  rows: {len(c_rows)}, columns: {len(c_header)}")
    for message in warnings:
        print(f"WARN: {message}")
    for message in failures:
        print(f"FAIL: {message}")
    print("RESULT: " + ("FAIL" if failures else "PASS"))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
