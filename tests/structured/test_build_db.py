import os
import sqlite3
import time

import pytest

from app.structured import build_db


def _q(path, sql, params=()):
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def test_build_counts_every_table(tmp_path, data_dir):
    out = tmp_path / "x.db"
    counts = build_db.build(data_dir, out)
    assert counts == {
        "courses": 6,             # the duplicate EECS 678 row is dropped
        "faculty": 4,
        "tuition_rates": 4,
        "mandatory_fees": 7,
        "college_fees": 2,
        "tuition_items": counts["tuition_items"],
        "housing_rates": 5,
        "housing_info": counts["housing_info"],
        "calendar_events": counts["calendar_events"],
    }
    assert counts["tuition_items"] > 0 and counts["housing_info"] > 0 and counts["calendar_events"] >= 9
    assert _q(out, "SELECT value FROM meta WHERE key = 'schema_version'") == [(build_db.SCHEMA_VERSION,)]


def test_course_codes_lose_their_no_break_spaces(tmp_path, data_dir):
    out = tmp_path / "x.db"
    build_db.build(data_dir, out)
    rows = _q(out, "SELECT code, credits, prerequisites FROM courses WHERE code = 'EECS 678'")
    assert rows == [("EECS 678", 4, "EECS 348 and upper-level EECS eligibility")]
    assert not _q(out, "SELECT code FROM courses WHERE code LIKE ? OR prerequisites LIKE ?", ("% %", "% %"))


def test_faculty_research_interests_are_split(tmp_path, data_dir):
    out = tmp_path / "x.db"
    build_db.build(data_dir, out)
    (interests,) = _q(out, "SELECT research_interests FROM faculty WHERE name = 'Fengjun Li'")[0]
    assert interests == "IoT Security and privacy; Adversarial Machine Learning; Network security"
    # Split words are searchable on their own.
    assert _q(out, "SELECT name FROM faculty_fts WHERE faculty_fts MATCH 'adversarial'") == [("Fengjun Li",)]


def test_split_runon_and_parsers():
    assert build_db.split_runon("Research interests:Moving targetEnterprise security") == ["Moving target", "Enterprise security"]
    assert build_db.split_runon(None) == []
    assert build_db.parse_money("$1,117.10 per credit hour") == 1117.10
    assert build_db.parse_money("free") is None
    assert build_db.parse_date("Friday, December 19, 2025 at 11:59 PM") == "2025-12-19"
    assert build_db.parse_date("No classes") is None


def test_fee_brackets_and_rates(tmp_path, data_dir):
    out = tmp_path / "x.db"
    build_db.build(data_dir, out)
    assert ("graduate", "fall_spring", 6.0, None, 287.1, "flat") in _q(
        out, "SELECT career, term, min_hours, max_hours, amount, basis FROM mandatory_fees WHERE fee = 'student_fee'")
    assert _q(out, "SELECT amount, basis FROM mandatory_fees WHERE fee = 'infrastructure_fee'") == [(3.0, "per_credit_hour")]
    assert _q(out, "SELECT per_credit_hour FROM tuition_rates WHERE career = 'graduate' AND residency = 'non_resident'") == [(1117.1,)]


def test_housing_rates_are_numbers(tmp_path, data_dir):
    out = tmp_path / "x.db"
    build_db.build(data_dir, out)
    rows = _q(out, "SELECT name, category, room_type, annual, semester_text, bath FROM housing_rates ORDER BY annual")
    assert rows[0] == ("Grace Pearson Hall", "scholarship_hall", "Traditional", 5328.0, "$2,664", None)
    assert ("Corbin Hall", "residence_hall", "2 person", 8346.0, "$4,173", "Community") in rows


def test_calendar_rows_keep_their_labels_and_dates(tmp_path, data_dir):
    out = tmp_path / "x.db"
    build_db.build(data_dir, out)
    rows = _q(out, "SELECT semester_id, event, date_iso FROM calendar_events")
    assert ("spring_2026", "First day of classes", "2026-01-20") in rows
    assert ("spring_2026", "Last day to drop without a W > Date", "2026-02-09") in rows
    assert ("spring_2026", "100% refund > Last day", "2026-01-26") in rows


def test_missing_sources_leave_empty_tables(tmp_path, data_dir):
    (data_dir / "housing" / "housing.json").unlink()
    out = tmp_path / "x.db"
    counts = build_db.build(data_dir, out)
    assert "housing_rates" not in counts
    assert _q(out, "SELECT count(*) FROM housing_rates") == [(0,)]


def test_build_is_atomic_and_stale_check_follows_sources(tmp_path, data_dir):
    out = tmp_path / "x.db"
    assert build_db.is_stale(out, data_dir)
    build_db.build(data_dir, out)
    assert not build_db.is_stale(out, data_dir)
    assert not list(tmp_path.glob(".babyjay-*"))   # no temp files left behind
    later = time.time() + 10
    os.utime(data_dir / "tuition" / "tuition_fees.json", (later, later))
    assert build_db.is_stale(out, data_dir)


def test_cli(tmp_path, data_dir, capsys):
    out = tmp_path / "cli.db"
    assert build_db.main(["--data-dir", str(data_dir), "--out", str(out)]) == 0
    assert out.exists() and "courses" in capsys.readouterr().out
    assert build_db.main(["--data-dir", str(tmp_path / "empty"), "--out", str(out)]) == 1
