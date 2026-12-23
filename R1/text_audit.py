#!/usr/bin/env python3
"""
Text-provenance screen for Time-MMD weekly text (Reviewer 1.1 / Reviewer 4.1).

For every row it extracts the dates/years that the text itself mentions and flags
rows whose text refers to a date later than the row's own end_date. It is a SCREEN:
a flag means "inspect this row by hand", not "leakage proven"; absence of flags does
not prove availability (publication-date metadata is not in the file).

Usage
-----
python text_audit.py --csv US_FLURATIO_Week.csv \
    --date-col end_date --text-col Final_Search_6 --out audit_out

Column names are assumptions: print `pd.read_csv(path).columns` and pass the real ones.
The chronological split mimics the paper's 80/10/10 (row-based; window-based boundaries
differ by at most ~lookback+horizon rows).
"""
import argparse
import os
import re

import pandas as pd

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], start=1)}
MON_ABBR = {k[:3]: v for k, v in MONTHS.items()}

ISO = re.compile(r"\b((?:19|20)\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
MONTH_YEAR = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|"
    r"November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?"
    r"\s+(?:\d{1,2},?\s+)?((?:19|20)\d{2})\b", re.I)
YEAR = re.compile(r"(?<![\d./-])((?:19|20)\d{2})(?![\d])")
YEAR_LOOSE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")  # for URLs such as /2019/04/
SOURCE_MARK = re.compile(r"\[\s*source", re.I)


def split_body_source(text):
    m = SOURCE_MARK.search(text)
    return (text[:m.start()], text[m.start():]) if m else (text, "")


def month_num(name):
    n = name.lower().rstrip(".")
    return MONTHS.get(n) or MON_ABBR.get(n[:3])


def latest_mentions(text, loose=False):
    """Return (latest explicit date as Timestamp or NaT, latest bare year or None, snippet).
    loose=True also counts years glued to '/', '.', '-' (use for the source/URL block)."""
    best_date, best_snip = pd.NaT, ""
    for m in ISO.finditer(text):
        d = pd.Timestamp(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if pd.isna(best_date) or d > best_date:
            best_date, best_snip = d, text[max(0, m.start() - 60): m.end() + 60]
    for m in MONTH_YEAR.finditer(text):
        mo = month_num(m.group(1))
        if mo is None:
            continue
        d = pd.Timestamp(int(m.group(2)), mo, 1)
        if pd.isna(best_date) or d > best_date:
            best_date, best_snip = d, text[max(0, m.start() - 60): m.end() + 60]
    year_re = YEAR_LOOSE if loose else YEAR
    years = [(int(m.group(1)), m.start(), m.end()) for m in year_re.finditer(text)]
    if years:
        y, s, e = max(years)
        return best_date, y, best_snip or text[max(0, s - 60): e + 60]
    return best_date, None, best_snip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--date-col", default="end_date")
    ap.add_argument("--text-col", default="Final_Search_6")
    ap.add_argument("--out", default="audit_out")
    ap.add_argument("--split", default="0.8,0.1,0.1")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(a.csv)
    for c in (a.date_col, a.text_col):
        if c not in df.columns:
            raise SystemExit(f"column {c!r} not in {list(df.columns)}")
    df["_end"] = pd.to_datetime(df[a.date_col], errors="coerce")
    df = df.sort_values("_end").reset_index(drop=True)
    df["_text"] = df[a.text_col].fillna("").astype(str)

    r_tr, r_va, r_te = [float(x) for x in a.split.split(",")]
    n = len(df)
    cut1, cut2 = int(n * r_tr), int(n * (r_tr + r_va))
    df["split"] = ["train"] * cut1 + ["val"] * (cut2 - cut1) + ["test"] * (n - cut2)

    rows = []
    for i, r in df.iterrows():
        body, src = split_body_source(r["_text"])
        bd, by, bsnip = latest_mentions(body)
        sd, sy, ssnip = latest_mentions(src, loose=True)
        end = r["_end"]
        rows.append(dict(
            row=i, end_date=end, split=r["split"], is_empty=(len(r["_text"].strip()) == 0),
            body_latest_date=bd, body_latest_year=by,
            body_future_date=bool(pd.notna(bd) and pd.notna(end) and bd > end),
            body_future_year=bool(by is not None and pd.notna(end) and by > end.year),
            body_year_gap=(by - end.year) if (by is not None and pd.notna(end)) else None,
            src_latest_year=sy,
            src_future_year=bool(sy is not None and pd.notna(end) and sy > end.year),
            snippet=(bsnip or ssnip).replace("\n", " ")))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.out, "all_rows.csv"), index=False)
    flagged = out[out.body_future_date | out.body_future_year | out.src_future_year]
    flagged.to_csv(os.path.join(a.out, "flagged_rows.csv"), index=False)

    print(f"rows: {n}   empty text: {int(out.is_empty.sum())}")
    summ = out.groupby("split")[["body_future_date", "body_future_year", "src_future_year"]].mean() * 100
    summ["n_rows"] = out.groupby("split").size()
    summ["max_year_gap"] = out.groupby("split")["body_year_gap"].max()
    print("\nShare of rows (%) whose text/source mentions a date or year later than the row's end_date")
    print(summ.round(1).to_string())
    print(f"\nflagged rows written to {os.path.join(a.out, 'flagged_rows.csv')} ({len(flagged)} rows)")
    print("Inspect the largest-gap rows by hand, then report counts per split in the paper.")
    print(flagged.sort_values("body_year_gap", ascending=False)
          .head(10)[["end_date", "split", "body_latest_year", "body_year_gap", "snippet"]].to_string())


if __name__ == "__main__":
    main()
