"""
Build the structured KU database from the JSON files in data/.

    python -m app.structured.build_db                 # data/ → data/structured/babyjay.db
    python -m app.structured.build_db --data-dir D --out F

Tables (all text is NFKC-normalized, so "EECS 348" is stored as "EECS 348"):

    courses            one row per catalog course (courses/all_courses.json)
    courses_fts        FTS5 over code, title, description
    faculty            one row per person (all_faculty_combined.json)
    faculty_fts        FTS5 over name, research interests, department
    tuition_rates      base tuition per credit hour by campus / career / residency
    mandatory_fees     student, wellness and infrastructure fees with their hour brackets
    college_fees       per-credit-hour course fees by school
    tuition_items      every other leaf of tuition_fees.json (payment, refunds, contacts, FAQs)
    housing_rates      one row per hall and room type, with the annual rate as a number
    housing_info       the non-rate housing facts (contacts, deadlines, cheapest options, FAQs)
    calendar_events    every dated item of every semester, with an ISO date when one parses
    meta               build time and the source files it was built from

The build writes to a temporary file and renames it into place, so a reader
never sees a half-built database. It is deterministic for the same inputs.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import sqlite3
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "structured" / "babyjay.db"

# Source files, relative to the data dir. A missing source is skipped (its tables stay empty).
SOURCES: Dict[str, str] = {
    "courses": "courses/all_courses.json",
    "faculty": "all_faculty_combined.json",
    "tuition": "tuition/tuition_fees.json",
    "housing": "housing/housing.json",
    "calendar": "academic_calendar/academic_calendar.json",
}

SCHEMA_VERSION = "1"

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE courses (
    code TEXT PRIMARY KEY,           -- "EECS 678"
    subject TEXT NOT NULL,
    number TEXT NOT NULL,
    title TEXT,
    credits INTEGER,
    level TEXT,                      -- undergraduate | graduate
    description TEXT,
    prerequisites TEXT,
    corequisites TEXT,
    school TEXT,
    department TEXT,
    ku_core TEXT
);
CREATE INDEX courses_subject ON courses(subject, number);
CREATE VIRTUAL TABLE courses_fts USING fts5(
    code, title, description, content='courses', content_rowid='rowid', tokenize='porter unicode61'
);

CREATE TABLE faculty (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    department_key TEXT,             -- "eecs"
    department TEXT,                 -- the department's display name
    title TEXT,
    office TEXT,
    phone TEXT,
    email TEXT,
    website TEXT,
    research_interests TEXT,         -- "; "-separated
    profile_url TEXT
);
CREATE INDEX faculty_dept ON faculty(department_key);
CREATE VIRTUAL TABLE faculty_fts USING fts5(
    name, research_interests, department, content='faculty', content_rowid='id', tokenize='porter unicode61'
);

CREATE TABLE tuition_rates (
    campus TEXT, career TEXT, residency TEXT,
    per_credit_hour REAL, per_credit_hour_text TEXT, annual_estimate_text TEXT,
    academic_year TEXT, note TEXT
);
CREATE TABLE mandatory_fees (
    fee TEXT, career TEXT, term TEXT,            -- career: undergraduate | graduate | all; term: fall_spring | summer | all
    min_hours REAL, max_hours REAL,              -- bracket; max_hours NULL = no upper bound
    amount REAL, basis TEXT, text TEXT           -- basis: per_credit_hour | flat
);
CREATE TABLE college_fees (school TEXT, per_credit_hour REAL, text TEXT);
CREATE TABLE tuition_items (section TEXT, item TEXT, value TEXT);

CREATE TABLE housing_rates (
    name TEXT, category TEXT, room_type TEXT,    -- category: residence_hall | scholarship_hall | apartment
    annual REAL, annual_text TEXT, semester_text TEXT,
    bath TEXT, note TEXT, academic_year TEXT
);
CREATE TABLE housing_info (section TEXT, item TEXT, value TEXT);

CREATE TABLE calendar_events (
    semester_id TEXT, semester TEXT, category TEXT, event TEXT,
    date_text TEXT, date_iso TEXT, url TEXT
);
CREATE INDEX calendar_semester ON calendar_events(semester_id);
"""


# ── text helpers ──────────────────────────────────────────────────────────────

def norm(value: Any) -> Optional[str]:
    """NFKC (no-break spaces → spaces), collapse whitespace; None and "" → None."""
    if value is None:
        return None
    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


# Scraped fields glue list items together: "Cybersecurity from a systems perspectiveMoving target
# defenses". A lowercase letter (or ")") followed by Upper+lower is an item boundary; "IoT Security"
# and "McLaughlin" style tokens are left alone only partly, which is fine for search.
_RUNON_RE = re.compile(r"(?<=[a-z\)\.])(?=[A-Z][a-z])")
_RESEARCH_PREFIX_RE = re.compile(r"^\s*research interests?\s*:\s*", re.IGNORECASE)


def split_runon(text: Optional[str]) -> List[str]:
    text = norm(text)
    if not text:
        return []
    text = _RESEARCH_PREFIX_RE.sub("", text)
    return [p.strip(" ;,") for p in _RUNON_RE.split(text) if p.strip(" ;,")]


_MONEY_RE = re.compile(r"\$\s?([\d,]+(?:\.\d+)?)")


def parse_money(text: Any) -> Optional[float]:
    """First dollar amount in the text as a float: "$1,117.10" → 1117.1."""
    m = _MONEY_RE.search(str(text or ""))
    return float(m.group(1).replace(",", "")) if m else None


_DATE_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(\d{1,2}),\s*(\d{4})"
)
_MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], start=1)}


def parse_date(text: Any) -> Optional[str]:
    """First "Month D, YYYY" in the text as ISO "YYYY-MM-DD"."""
    m = _DATE_RE.search(str(text or ""))
    if not m:
        return None
    try:
        return _dt.date(int(m.group(3)), _MONTHS[m.group(1)], int(m.group(2))).isoformat()
    except ValueError:
        return None


def humanize(key: str) -> str:
    """"first_day_of_classes" → "First day of classes"; "0_to_11.99_hours" → "0 to 11.99 hours"."""
    text = str(key).replace("_", " ").strip()
    return text[:1].upper() + text[1:]


# A list item labelled by one of these fields is shown as "<label> > <field>".
_LABEL_KEYS = ("name", "question", "event", "period")


def leaves(value: Any, path: Tuple[str, ...] = ()) -> Iterator[Tuple[Tuple[str, ...], str]]:
    """Every scalar inside nested dicts / lists, with its key path. List items of
    dicts are labelled by their name / question / event / period field when they have one."""
    if isinstance(value, dict):
        label = next((value[k] for k in _LABEL_KEYS if isinstance(value.get(k), str)), None)
        for k, v in value.items():
            if label is not None and v is label:
                continue
            yield from leaves(v, path + ((humanize(k),) if label is None else (str(label), humanize(k))))
    elif isinstance(value, list):
        if all(not isinstance(v, (dict, list)) for v in value):
            text = norm("; ".join(str(v) for v in value if v is not None))
            if text:
                yield path, text
        else:
            for v in value:
                yield from leaves(v, path)
    else:
        text = norm(value)
        if text:
            yield path, text


def _dedupe_path(path: Sequence[str]) -> Tuple[str, ...]:
    out: List[str] = []
    for p in path:
        if not out or out[-1] != p:
            out.append(p)
    return tuple(out)


# ── loaders: JSON → rows ──────────────────────────────────────────────────────

def course_rows(data: Dict[str, Any]) -> Iterator[Tuple]:
    seen = set()
    for c in data.get("courses", []):
        subject = norm(c.get("subject"))
        number = norm(c.get("number"))
        code = norm(c.get("course_code")) or (f"{subject} {number}" if subject and number else None)
        if not code or code in seen:
            continue
        seen.add(code)
        credits = c.get("credits")
        yield (
            code, subject or code.split(" ")[0], number or code.split(" ")[-1], norm(c.get("title")),
            int(credits) if isinstance(credits, (int, float)) else None, norm(c.get("level")),
            norm(c.get("description")), norm(c.get("prerequisites")), norm(c.get("corequisites")),
            norm(c.get("school")), norm(c.get("department")), norm(c.get("ku_core")),
        )


def faculty_rows(data: Dict[str, Any]) -> Iterator[Tuple]:
    for dept_key in sorted(data):
        dept = data[dept_key] or {}
        dept_name = norm(dept.get("name")) or humanize(dept_key)
        for f in dept.get("faculty", []) or []:
            name = norm(f.get("name"))
            if not name:
                continue
            interests: List[str] = []
            for chunk in f.get("research_interests") or []:
                interests.extend(split_runon(chunk))
            title = "; ".join(split_runon(f.get("title"))) or None
            yield (
                name, dept_key, dept_name, title, norm(f.get("office")), norm(f.get("phone")),
                norm(f.get("email")), norm(f.get("website")), "; ".join(interests) or None,
                norm(f.get("profile_url")),
            )


_BRACKET_RANGE_RE = re.compile(r"^(\d+(?:\.\d+)?)_to_(\d+(?:\.\d+)?)_hours$")
_BRACKET_PLUS_RE = re.compile(r"^(\d+(?:\.\d+)?)_plus_hours$")


def _fee_rows(fee: str, career: str, by_term: Dict[str, Any]) -> Iterator[Tuple]:
    for term, brackets in (by_term or {}).items():
        for bracket, text in (brackets or {}).items():
            m = _BRACKET_RANGE_RE.match(bracket)
            p = _BRACKET_PLUS_RE.match(bracket)
            if m:
                lo, hi = float(m.group(1)), float(m.group(2))
            elif p:
                lo, hi = float(p.group(1)), None
            else:
                continue
            text = norm(text)
            basis = "per_credit_hour" if "per credit hour" in (text or "").lower() else "flat"
            yield (fee, career, term, lo, hi, parse_money(text) or 0.0, basis, text)


def tuition_tables(data: Dict[str, Any]) -> Dict[str, List[Tuple]]:
    tf = data.get("tuition_and_fees", {}) or {}
    year = norm(tf.get("academic_year"))
    rates: List[Tuple] = []
    base = tf.get("base_tuition_rates", {}) or {}
    note = norm(base.get("note"))
    for campus, careers in base.items():
        if not isinstance(careers, dict):
            continue
        for career, by_res in careers.items():
            if not isinstance(by_res, dict):
                continue
            for residency, r in by_res.items():
                if isinstance(r, dict) and r.get("per_credit_hour"):
                    rates.append((
                        campus, career, residency, parse_money(r["per_credit_hour"]), norm(r["per_credit_hour"]),
                        norm(r.get("estimated_annual_30_hours")), year, note,
                    ))

    fees: List[Tuple] = []
    mf = tf.get("mandatory_fees", {}) or {}
    for career, by_term in (mf.get("student_fee") or {}).items():
        fees.extend(_fee_rows("student_fee", career, by_term))
    for _who, by_term in (mf.get("wellness_fee") or {}).items():
        fees.extend(_fee_rows("wellness_fee", "all", by_term))
    infra = norm(mf.get("infrastructure_fee"))
    if infra:
        fees.append(("infrastructure_fee", "all", "all", 0.0, None, parse_money(infra) or 0.0, "per_credit_hour", infra))

    college = [
        (school, parse_money(text), norm(text))
        for school, text in (tf.get("college_school_fees_per_credit_hour") or {}).items()
    ]

    items: List[Tuple] = []
    skip = {"base_tuition_rates", "mandatory_fees", "college_school_fees_per_credit_hour"}
    for section, value in tf.items():
        if section in skip:
            continue
        for path, text in leaves(value):
            items.append((humanize(section), " > ".join(_dedupe_path(path)) or humanize(section), text))
    # Edwards campus surcharge lives under base rates but is not a rate row.
    if base.get("edwards_campus_fee"):
        items.append(("Base tuition rates", "Edwards campus fee", norm(base["edwards_campus_fee"])))
    for faq in data.get("tuition_faqs", []) or []:
        if faq.get("question") and faq.get("answer"):
            items.append(("FAQ", norm(faq["question"]), norm(faq["answer"])))
    return {"tuition_rates": rates, "mandatory_fees": fees, "college_fees": college, "tuition_items": items}


_RATE_RE = re.compile(r"(\$[\d,]+(?:\.\d+)?)\s*/\s*year(?:\s*\((\$[\d,]+(?:\.\d+)?)\s*/\s*semester\))?")


def _rate(text: Any) -> Tuple[Optional[float], Optional[str], Optional[str]]:
    text = norm(text)
    m = _RATE_RE.search(text or "")
    if not m:
        return parse_money(text), text, None
    return parse_money(m.group(1)), m.group(1), m.group(2)


def housing_tables(data: Dict[str, Any]) -> Dict[str, List[Tuple]]:
    h = data.get("housing", {}) or {}
    year = norm(h.get("academic_year"))
    rates: List[Tuple] = []

    def add(name: Any, category: str, room_type: str, rate_text: Any, bath: Any = None, note: Any = None) -> None:
        annual, annual_text, semester_text = _rate(rate_text)
        rates.append((norm(name), category, humanize(room_type), annual, annual_text, semester_text,
                      norm(bath), norm(note), year))

    for loc in (h.get("residence_halls") or {}).get("locations", []) or []:
        for room, text in (loc.get("rates_2026_27") or {}).items():
            add(loc.get("name"), "residence_hall", room, text, loc.get("bath"), loc.get("note"))
    for hall in (h.get("scholarship_halls") or {}).get("halls", []) or []:
        note = f"Dining: {hall['dining_cost']}" if hall.get("dining_cost") else None
        add(hall.get("name"), "scholarship_hall", hall.get("type") or "standard", hall.get("rate_2026_27"), None, note)
    for loc in (h.get("apartments") or {}).get("locations", []) or []:
        for room, text in (loc.get("rates_2026_27") or {}).items():
            buildings = "; ".join(loc.get("buildings") or [])
            note = "; ".join(p for p in (norm(loc.get("note")), f"Buildings: {buildings}" if buildings else None) if p)
            add(loc.get("name"), "apartment", room, text, None, note or None)

    info: List[Tuple] = []
    for section, value in h.items():
        if section in ("academic_year", "last_updated", "source"):
            continue
        if isinstance(value, dict):
            value = {k: v for k, v in value.items() if k not in ("locations", "halls")}
        for path, text in leaves(value):
            info.append((humanize(section), " > ".join(_dedupe_path(path)) or humanize(section), text))
    for faq in data.get("housing_faqs", []) or []:
        if faq.get("question") and faq.get("answer"):
            info.append(("FAQ", norm(faq["question"]), norm(faq["answer"])))
    return {"housing_rates": rates, "housing_info": info}


def calendar_rows(data: Dict[str, Any]) -> Iterator[Tuple]:
    cal = data.get("academic_calendar", {}) or {}
    for sem in cal.get("semesters", []) or []:
        sid, sname, url = sem.get("id"), norm(sem.get("name")), norm(sem.get("url"))
        for category, value in sem.items():
            if category in ("id", "name", "url"):
                continue
            for path, text in leaves(value):
                event = " > ".join(_dedupe_path(path)) or humanize(category)
                yield (sid, sname, humanize(category), event, text, parse_date(text), url)
    recess = cal.get("winter_recess_2025_2026")
    if recess:
        for path, text in leaves(recess):
            yield ("winter_recess_2025_2026", "Winter recess 2025-2026", "Winter recess",
                   " > ".join(path), text, parse_date(text), None)


# ── build ─────────────────────────────────────────────────────────────────────

def _load(data_dir: Path, rel: str) -> Optional[Dict[str, Any]]:
    path = data_dir / rel
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _insert(conn: sqlite3.Connection, table: str, rows: Iterable[Tuple]) -> int:
    rows = list(rows)
    if rows:
        marks = ",".join("?" * len(rows[0]))
        conn.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)
    return len(rows)


def source_paths(data_dir: Path = DEFAULT_DATA_DIR) -> List[Path]:
    return [data_dir / rel for rel in SOURCES.values() if (data_dir / rel).exists()]


def build(data_dir: Path = DEFAULT_DATA_DIR, out: Path = DEFAULT_DB_PATH, verbose: bool = False) -> Dict[str, int]:
    """Build the database at `out` from `data_dir`; return row counts per table."""
    data_dir, out = Path(data_dir), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".babyjay-", suffix=".db", dir=out.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    counts: Dict[str, int] = {}
    try:
        conn = sqlite3.connect(tmp)
        conn.executescript(SCHEMA)
        with conn:
            courses = _load(data_dir, SOURCES["courses"])
            if courses:
                counts["courses"] = _insert(conn, "courses", course_rows(courses))
                conn.execute("INSERT INTO courses_fts(rowid, code, title, description) "
                             "SELECT rowid, code, title, description FROM courses")

            faculty = _load(data_dir, SOURCES["faculty"])
            if faculty:
                counts["faculty"] = _insert(conn, "faculty", ((i, *row) for i, row in enumerate(faculty_rows(faculty), 1)))
                conn.execute("INSERT INTO faculty_fts(rowid, name, research_interests, department) "
                             "SELECT id, name, research_interests, department FROM faculty")

            tuition = _load(data_dir, SOURCES["tuition"])
            if tuition:
                for table, rows in tuition_tables(tuition).items():
                    counts[table] = _insert(conn, table, rows)

            housing = _load(data_dir, SOURCES["housing"])
            if housing:
                for table, rows in housing_tables(housing).items():
                    counts[table] = _insert(conn, table, rows)

            calendar = _load(data_dir, SOURCES["calendar"])
            if calendar:
                counts["calendar_events"] = _insert(conn, "calendar_events", calendar_rows(calendar))

            meta = {
                "schema_version": SCHEMA_VERSION,
                "built_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                "sources": json.dumps({k: v for k, v in SOURCES.items() if (data_dir / v).exists()}, sort_keys=True),
                "counts": json.dumps(counts, sort_keys=True),
            }
            _insert(conn, "meta", meta.items())
        conn.close()
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()
    if verbose:
        for table, n in counts.items():
            print(f"  {table:16s} {n:6d} rows")
    return counts


def is_stale(db_path: Path = DEFAULT_DB_PATH, data_dir: Path = DEFAULT_DATA_DIR) -> bool:
    """True when the database is missing or older than any of its source files."""
    db_path = Path(db_path)
    if not db_path.exists():
        return True
    built = db_path.stat().st_mtime
    return any(p.stat().st_mtime > built for p in source_paths(Path(data_dir)))


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.structured.build_db", description=__doc__.split("\n\n")[0])
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_DB_PATH)
    args = p.parse_args(argv)
    if not source_paths(args.data_dir):
        print(f"No source JSON found under {args.data_dir}", file=sys.stderr)
        return 1
    print(f"Building {args.out} from {args.data_dir}")
    build(args.data_dir, args.out, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
