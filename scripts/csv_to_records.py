"""Turn B's ASR output CSVs into one contract JSON record per segment.

run_feedback reads <asr-dir>/<source>/<segment_id>.json, but B delivers one CSV
per model with the columns:
    segment_id, source, model, transcript, words (JSON list), confidence, start_time, end_time

This script writes each row as a record with empty feedback and no fluency, so
run_feedback can add both. Word indices are renumbered 0..n-1 because some
files repeat an index (e.g. an inserted filler shares "i": 0 with the next word),
and alignment relies on the index matching the word's position.

Usage (from the repo root):
    python -m scripts.csv_to_records data/interim/whisper_outputs.csv \\
        data/interim/crisperwhisper_outputs.csv data/interim/vosk_outputs.csv \\
        --out-dir data/processed/asr
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.feedback import io

csv.field_size_limit(sys.maxsize)  # the words column can be long


def to_words(raw: str, stats: Counter) -> list[dict]:
    """Contract word list: empty words dropped, indices renumbered."""
    words = []
    for w in json.loads(raw):
        text = str(w.get("word") or "").strip()
        if not text:
            stats["empty_words"] += 1
            continue
        if w.get("i") != len(words):
            stats["reindexed_words"] += 1
        words.append({
            "i": len(words),
            "word": text,
            "start": w.get("start"),
            "end": w.get("end"),
            "confidence": w.get("confidence"),
        })
    return words


def row_to_record(row: dict, created_at: str, stats: Counter) -> dict:
    """One CSV row as a contract record (feedback added later by run_feedback)."""
    return {
        "schema_version": "0.1",
        "segment_id": row["segment_id"],
        "source": row["source"],
        "model": row["model"] or None,
        "transcript": row["transcript"],
        "words": to_words(row["words"], stats),
        "fluency": None,
        "feedback": [],
        "created_at": created_at,
    }


def convert(csv_path: Path, out_dir: Path) -> Counter:
    """Write every row of one CSV. A bad row is reported and skipped."""
    stats: Counter = Counter()
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                record = row_to_record(row, created_at, stats)
                io.save(record, out_dir / record["source"] / f"{record['segment_id']}.json")
                stats["written"] += 1
            except (ValueError, KeyError) as err:  # JSONDecodeError is a ValueError
                stats["failed"] += 1
                print(f"  skipped {row.get('segment_id')}: {str(err).splitlines()[0]}")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Split ASR output CSVs into contract JSON records.")
    ap.add_argument("csv", type=Path, nargs="+", help="ASR output CSV files (one per model)")
    ap.add_argument("--out-dir", type=Path, required=True, help="writes <out-dir>/<source>/<id>.json")
    args = ap.parse_args()

    for path in args.csv:
        stats = convert(path, args.out_dir)
        print(f"{path.name}: written {stats['written']}  failed {stats['failed']}  "
              f"reindexed words {stats['reindexed_words']}  empty words dropped {stats['empty_words']}")


if __name__ == "__main__":
    main()
