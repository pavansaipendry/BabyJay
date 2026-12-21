import pytest

from app.structured import store


def test_course_codes_are_normalized():
    assert store.course_codes("eecs168 and EECS 649, math-104") == ["EECS 168", "EECS 649", "MATH 104"]
    assert store.course_codes("no codes here") == []


def test_lookup_course_exact_rows_in_the_order_asked(db):
    rows = store.lookup_course(codes="EECS 678 and EECS 168")
    assert [(r["code"], r["credits"]) for r in rows] == [("EECS 678", 4), ("EECS 168", 4)]
    assert store.lookup_course(codes="EECS 999") == []


def test_lookup_course_topic_search_with_filters(db):
    rows = store.lookup_course(query="networking", subject="EECS")
    assert rows[0]["code"] == "EECS 563"
    assert all(r["code"].startswith("EECS") for r in rows)
    assert store.lookup_course(query="networking", level="undergraduate") == []
    assert store.lookup_course() == []


def test_prerequisite_chain_walks_every_level_once(db):
    rows = store.lookup_course(prerequisite_chain_for="EECS 678")
    assert [(r["code"], r["chain_depth"]) for r in rows] == [
        ("EECS 678", 0), ("EECS 348", 1), ("EECS 268", 2), ("EECS 168", 3), ("MATH 104", 4),
    ]


def test_find_faculty_by_name_matches_whole_name_words(db):
    assert [r["email"] for r in store.find_faculty(name="Fengjun Li")] == ["fli@eecs.ku.edu"]
    # "Li" alone matches people named Li, not "Lisa".
    assert sorted(r["name"] for r in store.find_faculty(name="Li")) == ["Ada Li", "Fengjun Li"]
    assert [r["name"] for r in store.find_faculty(name="Li", department="EECS")] == ["Fengjun Li"]
    # A typo in one part falls back to the longest part.
    assert [r["name"] for r in store.find_faculty(name="Fengjun Lee")] == ["Fengjun Li"]


def test_find_faculty_by_research_area(db):
    assert [r["name"] for r in store.find_faculty(research_area="cybersecurity", department="computer science")] == ["Alexandru Bardas"]
    assert [r["name"] for r in store.find_faculty(research_area="probability")] == ["Ada Li"]
    assert store.find_faculty() == []


def test_tuition_rates_and_estimate(db):
    out = store.get_tuition(career="grad", residency="out-of-state", credit_hours=9)
    assert [(r["career"], r["residency"], r["per_credit_hour"]) for r in out["rates"]] == [("graduate", "non_resident", 1117.1)]
    lines = {l["item"]: l["amount"] for l in out["estimate"]}
    assert lines == {
        "Base tuition": 10053.9,
        "Infrastructure fee": 27.0,
        "Student fee": 287.1,           # graduate, 6+ hours: flat
        "Wellness fee": 245.4,
        "Estimated total": 10613.4,
    }


def test_tuition_estimate_uses_the_hour_bracket_and_school_fee(db):
    out = store.get_tuition(career="undergraduate", residency="in-state", credit_hours=7, school="engineering")
    lines = {l["item"]: l["amount"] for l in out["estimate"]}
    assert lines["Base tuition"] == 2636.2
    assert lines["Student fee"] == round(7 * 23.24, 2)   # under 12 hours: per credit hour
    assert lines["Engineering course fee"] == 665.0
    assert lines["Estimated total"] == round(sum(v for k, v in lines.items() if k != "Estimated total"), 2)


def test_tuition_without_a_single_rate_has_no_estimate(db):
    out = store.get_tuition(credit_hours=9)
    assert len(out["rates"]) == 4 and "estimate" not in out


def test_tuition_topic_facts(db):
    facts = store.get_tuition(topic="refund policy")["facts"]
    assert any("withdrawal date" in f["value"] for f in facts)


def test_housing_cheapest_first_and_filters(db):
    rates = store.get_housing()["rates"]
    assert [r["annual_text"] for r in rates] == sorted((r["annual_text"] for r in rates), key=lambda t: float(t[1:].replace(",", "")))
    assert rates[0]["name"] == "Grace Pearson Hall"
    halls = store.get_housing(category="residence halls")["rates"]
    assert {r["category"] for r in halls} == {"residence_hall"} and halls[0]["name"] == "Ellsworth Hall"
    corbin = store.get_housing(name="Corbin Hall")["rates"]
    assert [(r["room_type"], r["bath"]) for r in corbin] == [("2 person", "Community"), ("1 person", "Community")]
    assert [r["name"] for r in store.get_housing(max_annual=6100)["rates"]] == ["Grace Pearson Hall", "Jayhawker Towers"]


def test_housing_topic_only_returns_facts(db):
    out = store.get_housing(topic="application deadline")
    assert "rates" not in out and any("January 15" in f["value"] for f in out["facts"])


@pytest.mark.parametrize("text,expected", [
    ("Spring 2026", "spring_2026"), ("spring_2026", "spring_2026"), ("Fall '25", "fall_2025"),
    ("summer", "summer"), ("next term", None),
])
def test_semester_id(text, expected):
    assert store.semester_id(text) == expected


def test_academic_dates(db):
    start = store.get_academic_dates("Spring 2026", "when does it start")
    assert start[0]["event"] == "First day of classes" and start[0]["date_iso"] == "2026-01-20"
    drop = store.get_academic_dates("Spring 2026", "last day to drop without a W")
    assert drop[0]["date_text"] == "Monday, February 9, 2026"
    finals = store.get_academic_dates("Spring 2026", "finals")
    assert {r["event"] for r in finals} >= {"Finals start", "Finals end"}
    # No semester given: a season in the event text picks the semester.
    assert [r["semester"] for r in store.get_academic_dates(None, "spring break")] == ["Spring 2026"]
    # A semester alone lists its rows.
    assert len(store.get_academic_dates("Fall 2025")) == 2
    assert store.get_academic_dates() == []


def test_connect_reports_a_missing_database(tmp_path, monkeypatch):
    monkeypatch.setenv("BABYJAY_STRUCTURED_DB", str(tmp_path / "nope.db"))
    monkeypatch.setattr(store, "_CHECKED", {})
    with pytest.raises(FileNotFoundError):
        store.connect()


def test_connections_are_read_only(db):
    conn = store.connect()
    try:
        with pytest.raises(Exception):
            conn.execute("DELETE FROM courses")
    finally:
        conn.close()


def test_hybrid_faculty_search_adds_semantic_matches(db):
    """Fengjun Li is listed under "security", not "cybersecurity": only the vector search finds her."""
    hits = [{"name": "Fengjun Li", "email": "fli@eecs.ku.edu"},
            {"name": "Alexandru Bardas", "email": "alexbardas@ku.edu"}]
    rows = store.find_faculty(research_area="cybersecurity", department="EECS", semantic_hits=hits)
    assert [(r["name"], r["matched_by"]) for r in rows] == [
        ("Alexandru Bardas", "keyword+semantic"), ("Fengjun Li", "semantic"),
    ]


def test_hybrid_faculty_search_matches_by_name_and_respects_department(db):
    hits = [{"name": "Ada Li", "email": ""}, {"name": "Lisa Example", "email": "lisa@ku.edu"},
            {"name": "Nobody Here", "email": "nobody@ku.edu"}]
    assert [r["name"] for r in store.find_faculty(research_area="anything", semantic_hits=hits)] == [
        "Ada Li", "Lisa Example"]
    assert [r["name"] for r in store.find_faculty(research_area="anything", department="math",
                                                  semantic_hits=hits)] == ["Ada Li"]


def test_hybrid_faculty_search_ranks_people_in_both_lists_first(db):
    # Keyword finds only Ada Li; the vector search ranks Lisa first and Ada second.
    hits = [{"email": "lisa@ku.edu"}, {"email": "ada@ku.edu"}]
    rows = store.find_faculty(research_area="probability", semantic_hits=hits)
    assert [r["name"] for r in rows] == ["Ada Li", "Lisa Example"]


def test_name_search_ignores_semantic_hits(db):
    hits = [{"email": "lisa@ku.edu"}]
    assert [r["name"] for r in store.find_faculty(name="Fengjun Li", semantic_hits=hits)] == ["Fengjun Li"]
