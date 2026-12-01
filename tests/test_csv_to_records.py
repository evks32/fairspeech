"""Tests for scripts/csv_to_records.py."""
import csv
import json

from scripts.csv_to_records import convert

FIELDS = ["segment_id", "source", "model", "transcript", "words",
          "confidence", "start_time", "end_time"]


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def row(segment_id, words, source="crisperwhisper"):
    return {"segment_id": segment_id, "source": source, "model": "m",
            "transcript": " ".join(w["word"] for w in words), "words": json.dumps(words),
            "confidence": "", "start_time": "", "end_time": ""}


def word(i, text, start=0.0):
    return {"i": i, "word": text, "start": start, "end": start + 0.2, "confidence": None}


def test_repeated_indices_are_renumbered(tmp_path):
    # An inserted filler shares index 0 with the next word, as in the CrisperWhisper file.
    write_csv(tmp_path / "in.csv", [row("SEG_1", [word(0, "uh"), word(0, "OKAY"), word(1, "NOW")])])

    stats = convert(tmp_path / "in.csv", tmp_path / "out")

    record = json.loads((tmp_path / "out" / "crisperwhisper" / "SEG_1.json").read_text())
    assert [(w["i"], w["word"]) for w in record["words"]] == [(0, "uh"), (1, "OKAY"), (2, "NOW")]
    assert record["feedback"] == [] and record["fluency"] is None
    assert stats["written"] == 1 and stats["reindexed_words"] == 2


def test_empty_words_are_dropped(tmp_path):
    write_csv(tmp_path / "in.csv", [row("SEG_2", [word(0, "hi"), word(1, " "), word(2, "there")])])

    stats = convert(tmp_path / "in.csv", tmp_path / "out")

    record = json.loads((tmp_path / "out" / "crisperwhisper" / "SEG_2.json").read_text())
    assert [w["word"] for w in record["words"]] == ["hi", "there"]
    assert stats["empty_words"] == 1


def test_bad_row_is_skipped(tmp_path):
    good = row("SEG_3", [word(0, "fine")], source="whisper")
    bad = dict(good, segment_id="SEG_4", words="not json")
    write_csv(tmp_path / "in.csv", [good, bad])

    stats = convert(tmp_path / "in.csv", tmp_path / "out")

    assert stats["written"] == 1 and stats["failed"] == 1
    assert not (tmp_path / "out" / "whisper" / "SEG_4.json").exists()
