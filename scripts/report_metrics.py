"""Summarise labelled feedback records into the RQ1 metric tables.

Reads the records written by run_feedback and, for every ASR source, computes
per accent group: flag counts, false feedback rate (FFR), FFR bounds for the
ambiguous flags, and the gap between the highest and lowest FFR. Each table is
given for all flags and separately for grammar and filler flags, because
filler flags dominate the counts and behave differently.

Inputs:
    <feedback-dir>/<source>/<id>.json   labelled records from run_feedback
    segment table (CSV)                 segment_id, speaker + the group column
Outputs:
    <out-dir>/metrics_by_group.csv      one row per source x flag type x group
    <out-dir>/gaps.csv                  one row per source x flag type

Usage (from the repo root):
    python -m scripts.report_metrics --segments data/interim/gold_dataset.csv \\
        --feedback-dir data/processed/feedback --out-dir data/processed/metrics \\
        --note "SIMULATED ASR outputs: pipeline validation only"
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from src.feedback.metrics import (
    _count_shown,
    false_feedback_rate,
    ffr_bounds,
    flag_rows,
    group_gap,
)

ASR_SOURCES = ("whisper", "crisperwhisper", "vosk")
FLAG_TYPES = ("all", "grammar", "filler")
ALL_GROUPS = "ALL"
UNKNOWN = "Unknown"  # segments with an empty group: shown, but left out of the gap


def read_table(path: Path, id_col: str, group_col: str) -> tuple[dict, dict]:
    """{segment_id: group} and {group: set of speakers} from the segment table.

    An empty group becomes UNKNOWN, so those segments stay visible in the tables.
    """
    groups, speakers = {}, defaultdict(set)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            group = (row[group_col] or "").strip() or UNKNOWN
            groups[row[id_col]] = group
            speakers[group].add(row.get("speaker", ""))
    return groups, speakers


def load_records(folder: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]


def summarise(rows: list[dict], group: str, n_segments: int, n_speakers: int) -> dict:
    """One table row: counts, FFR and its bounds for a set of flag rows."""
    c = _count_shown(rows)
    ffr = false_feedback_rate(rows)
    bounds = ffr_bounds(rows)
    return {
        "group": group,
        "segments": n_segments,
        "speakers": n_speakers,
        "false": c["false"],
        "genuine": c["genuine"],
        "ambiguous": c["ambiguous"],
        "ffr": ffr,
        "ffr_low": bounds[0] if bounds else None,
        "ffr_high": bounds[1] if bounds else None,
    }


def source_tables(records: list[dict], groups: dict, speakers: dict) -> tuple[list[dict], list[dict]]:
    """Group rows and gap rows for one ASR source, for every flag type."""
    rows = flag_rows(records, groups)
    seg_per_group = defaultdict(int)
    for rec in records:
        seg_per_group[groups[rec["segment_id"]]] += 1

    table, gaps = [], []
    for ftype in FLAG_TYPES:
        typed = rows if ftype == "all" else [r for r in rows if r["type"] == ftype]
        rates = {}
        for group in sorted(seg_per_group):
            in_group = [r for r in typed if r["group"] == group]
            line = summarise(in_group, group, seg_per_group[group], len(speakers[group]))
            if group != UNKNOWN:
                rates[group] = line["ffr"]
            table.append({"flag_type": ftype, **line})
        all_speakers = len(set().union(*speakers.values())) if speakers else 0
        table.append({"flag_type": ftype,
                      **summarise(typed, ALL_GROUPS, len(records), all_speakers)})

        valid = {g: r for g, r in rates.items() if r is not None}
        gap = group_gap(rates)  # None if fewer than two groups have an FFR
        named = gap is not None and gap > 0  # with no gap, no group is highest or lowest
        gaps.append({
            "flag_type": ftype,
            "gap": gap,
            "highest": max(valid, key=valid.get) if named else None,
            "lowest": min(valid, key=valid.get) if named else None,
        })
    return table, gaps


def fmt(value) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: fmt(v) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def print_table(source: str, table: list[dict], gaps: list[dict]) -> None:
    for ftype in FLAG_TYPES:
        print(f"\n### {source}, {ftype} flags")
        print("| group | segments | speakers | false | genuine | ambiguous | FFR | FFR bounds |")
        print("|---|---|---|---|---|---|---|---|")
        for r in (r for r in table if r["flag_type"] == ftype):
            print(f"| {r['group']} | {r['segments']} | {r['speakers']} | {r['false']} | "
                  f"{r['genuine']} | {r['ambiguous']} | {fmt(r['ffr'])} | "
                  f"{fmt(r['ffr_low'])}–{fmt(r['ffr_high'])} |")
        g = next(g for g in gaps if g["flag_type"] == ftype)
        names = f" (highest {g['highest']}, lowest {g['lowest']})" if g["highest"] else ""
        print(f"\nGap: {fmt(g['gap'])}{names}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Per-group FFR tables from labelled feedback records.")
    ap.add_argument("--segments", type=Path, required=True, help="segment table CSV")
    ap.add_argument("--feedback-dir", type=Path, required=True, help="output folder of run_feedback")
    ap.add_argument("--out-dir", type=Path, required=True, help="where the CSV tables are written")
    ap.add_argument("--id-column", default="segment_id")
    ap.add_argument("--group-column", default="accent_cluster")
    ap.add_argument("--note", default="", help="printed above the tables and added to each CSV row")
    args = ap.parse_args()

    groups, speakers = read_table(args.segments, args.id_column, args.group_column)
    all_rows, all_gaps = [], []
    if args.note:
        print(f"NOTE: {args.note}")
    for source in ASR_SOURCES:
        folder = args.feedback_dir / source
        if not folder.is_dir():
            continue
        table, gaps = source_tables(load_records(folder), groups, speakers)
        print_table(source, table, gaps)
        all_rows += [{"note": args.note, "source": source, **r} for r in table]
        all_gaps += [{"note": args.note, "source": source, **g} for g in gaps]

    if not all_rows:
        ap.error(f"no records found under {args.feedback_dir}/<{'|'.join(ASR_SOURCES)}>")
    write_csv(args.out_dir / "metrics_by_group.csv", all_rows)
    write_csv(args.out_dir / "gaps.csv", all_gaps)
    print(f"\nWrote {args.out_dir / 'metrics_by_group.csv'} and {args.out_dir / 'gaps.csv'}")


if __name__ == "__main__":
    main()
