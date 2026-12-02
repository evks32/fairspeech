"""Tests for scripts/report_metrics.py."""
import pytest

from scripts.report_metrics import UNKNOWN, read_table, source_tables


def flag(ftype, label, shown=True):
    return {"type": ftype, "label": label, "shown": shown, "category": "c"}


def record(segment_id, *flags):
    return {"segment_id": segment_id, "feedback": list(flags)}


GROUPS = {"S1": "A", "S2": "A", "S3": "B"}
SPEAKERS = {"A": {"spk1", "spk2"}, "B": {"spk3"}}


def row(table, ftype, group):
    return next(r for r in table if r["flag_type"] == ftype and r["group"] == group)


def test_ffr_per_group_type_and_overall():
    records = [
        record("S1", flag("grammar", "false"), flag("filler", "genuine")),
        record("S2", flag("grammar", "genuine"), flag("filler", "genuine")),
        record("S3", flag("grammar", "false"), flag("grammar", "ambiguous")),
    ]

    table, gaps = source_tables(records, GROUPS, SPEAKERS)

    a_all = row(table, "all", "A")
    assert (a_all["segments"], a_all["speakers"]) == (2, 2)
    assert a_all["ffr"] == pytest.approx(1 / 4)
    assert row(table, "grammar", "A")["ffr"] == pytest.approx(1 / 2)
    assert row(table, "filler", "A")["ffr"] == 0
    # Group B: 1 false, 0 genuine, 1 ambiguous -> FFR 1.0, bounds 0.5 to 1.0
    b = row(table, "all", "B")
    assert b["ffr"] == 1 and (b["ffr_low"], b["ffr_high"]) == (0.5, 1.0)
    assert row(table, "all", "ALL")["ffr"] == pytest.approx(2 / 5)

    gap_all = next(g for g in gaps if g["flag_type"] == "all")
    assert gap_all["gap"] == pytest.approx(0.75)
    assert (gap_all["highest"], gap_all["lowest"]) == ("B", "A")


def test_group_without_flags_of_a_type_has_no_ffr():
    records = [record("S1", flag("grammar", "false")), record("S3", flag("grammar", "genuine"))]

    table, gaps = source_tables(records, GROUPS, SPEAKERS)

    assert row(table, "filler", "A")["ffr"] is None
    assert next(g for g in gaps if g["flag_type"] == "filler")["gap"] is None


def test_unknown_group_is_reported_but_not_in_the_gap(tmp_path):
    path = tmp_path / "segments.csv"
    path.write_text("segment_id,speaker,accent_cluster\nS1,a,A\nS2,b,B\nS3,c, \n")
    groups, speakers = read_table(path, "segment_id", "accent_cluster")
    assert groups["S3"] == UNKNOWN

    records = [record("S1", flag("grammar", "genuine")), record("S2", flag("grammar", "false"),
               flag("grammar", "genuine")), record("S3", flag("grammar", "false"))]
    table, gaps = source_tables(records, groups, speakers)

    assert row(table, "all", UNKNOWN)["ffr"] == 1
    gap_all = next(g for g in gaps if g["flag_type"] == "all")
    assert gap_all["gap"] == pytest.approx(0.5)
    assert (gap_all["highest"], gap_all["lowest"]) == ("B", "A")


def test_equal_rates_name_no_highest_or_lowest_group():
    records = [record("S1", flag("filler", "genuine")), record("S3", flag("filler", "genuine"))]

    _, gaps = source_tables(records, GROUPS, SPEAKERS)

    gap = next(g for g in gaps if g["flag_type"] == "filler")
    assert gap["gap"] == 0
    assert gap["highest"] is None and gap["lowest"] is None
