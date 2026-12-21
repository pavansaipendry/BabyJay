"""
Read-only queries over the structured KU database (see build_db.py).

Each public function backs one lookup tool and returns plain dicts, one per row,
exactly as stored. Nothing here calls a model or the network.

    lookup_course(codes=..., query=..., subject=..., level=..., prerequisite_chain=...)
    find_faculty(name=..., research_area=..., department=...)
    get_tuition(career=..., residency=..., credit_hours=..., term=..., school=..., topic=...)
    get_housing(name=..., category=..., max_annual=..., topic=...)
    get_academic_dates(semester=..., event=...)

The database path is BABYJAY_STRUCTURED_DB when set, else data/structured/babyjay.db.
connect() rebuilds the default database once per process when it is missing or
older than its JSON sources, so a fresh checkout with data/ just works.
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from app.structured import build_db

_BUILD_LOCK = threading.Lock()
_CHECKED: Dict[str, bool] = {}


def db_path() -> Path:
    env = os.getenv("BABYJAY_STRUCTURED_DB")
    return Path(env) if env else build_db.DEFAULT_DB_PATH


def connect(path: Optional[Path] = None) -> sqlite3.Connection:
    """A new read-only connection (one per call, so worker threads never share one)."""
    path = Path(path) if path else db_path()
    key = str(path)
    if not _CHECKED.get(key):
        with _BUILD_LOCK:
            if not _CHECKED.get(key):
                if path == build_db.DEFAULT_DB_PATH and build_db.is_stale(path):
                    if build_db.source_paths():
                        build_db.build(out=path)
                if not path.exists():
                    raise FileNotFoundError(
                        f"structured database not found at {path}; run python -m app.structured.build_db"
                    )
                _CHECKED[key] = True
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _rows(sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
    conn = connect()
    try:
        return [dict(r) for r in conn.execute(sql, list(params))]
    finally:
        conn.close()


# ── text helpers ──────────────────────────────────────────────────────────────

_STOPWORDS = frozenset("""
a an and are at be by can course courses class classes do does for from have how i in is it ku
kansas me my of on or related relate s that the their them there this to university what when
where which who whom with work works working about any offer offers offered professor professors
faculty research researcher researchers area areas interest interests department dept eecs on
""".split())


def _clean(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text or ""))).strip()


def terms(text: Any, keep: Iterable[str] = ()) -> List[str]:
    """Lowercase keyword tokens of a free-text query, without filler words."""
    keep = set(keep)
    out: List[str] = []
    for t in re.findall(r"[a-z0-9]+", _clean(text).lower()):
        if (t in keep or (t not in _STOPWORDS and len(t) > 1)) and t not in out:
            out.append(t)
    return out


def _fts_query(text: Any) -> Optional[str]:
    """OR of quoted tokens (prefix match), safe to pass to FTS5 MATCH."""
    toks = terms(text)
    return " OR ".join(f'"{t}"*' for t in toks) if toks else None


def _like_score(columns: Sequence[str], words: Sequence[str]) -> Tuple[str, List[str]]:
    """SQL expression counting how many words appear in any of the columns."""
    if not words:
        return "0", []
    hay = " || ' ' || ".join(f"lower(coalesce({c}, ''))" for c in columns)
    parts = [f"(instr({hay}, ?) > 0)" for _ in words]
    return "(" + " + ".join(parts) + ")", list(words)


# ── courses ───────────────────────────────────────────────────────────────────

_CODE_RE = re.compile(r"\b([A-Za-z]{2,5})\s*-?\s*(\d{3,4})\b")
_COURSE_COLUMNS = "code, title, credits, level, prerequisites, corequisites, department, description"


def course_codes(text: Any) -> List[str]:
    """Every course code in the text, normalized: "eecs168 and EECS 649" → ["EECS 168", "EECS 649"]."""
    out: List[str] = []
    for subj, num in _CODE_RE.findall(_clean(text)):
        code = f"{subj.upper()} {num}"
        if code not in out:
            out.append(code)
    return out


def _courses_by_code(codes: Sequence[str]) -> List[Dict[str, Any]]:
    if not codes:
        return []
    marks = ",".join("?" * len(codes))
    found = {r["code"]: r for r in _rows(f"SELECT {_COURSE_COLUMNS} FROM courses WHERE code IN ({marks})", codes)}
    return [found[c] for c in codes if c in found]


def prerequisite_chain(code: str, max_depth: int = 4) -> List[Dict[str, Any]]:
    """The course and every course named in its prerequisites, breadth first, each once."""
    seen: List[str] = []
    frontier = [code]
    out: List[Dict[str, Any]] = []
    for depth in range(max_depth + 1):
        rows = _courses_by_code([c for c in frontier if c not in seen])
        nxt: List[str] = []
        for r in rows:
            seen.append(r["code"])
            out.append({**r, "chain_depth": depth})
            for c in course_codes(f"{r.get('prerequisites') or ''} {r.get('corequisites') or ''}"):
                if c not in seen and c not in nxt:
                    nxt.append(c)
        if not nxt:
            break
        frontier = nxt
    return out


def lookup_course(
    codes: Optional[str] = None,
    query: Optional[str] = None,
    subject: Optional[str] = None,
    level: Optional[str] = None,
    prerequisite_chain_for: Optional[str] = None,
    limit: int = 8,
) -> List[Dict[str, Any]]:
    """Exact rows for the course codes named in `codes`; otherwise a keyword search
    over titles and descriptions, optionally limited to a subject / level."""
    limit = max(1, min(int(limit or 8), 25))
    if prerequisite_chain_for:
        code = (course_codes(prerequisite_chain_for) or [None])[0]
        if code:
            return prerequisite_chain(code)
    wanted = course_codes(codes) if codes else []
    if wanted:
        return _courses_by_code(wanted)
    match = _fts_query(query)
    where, params = [], []
    if subject:
        where.append("c.subject = ?")
        params.append(_clean(subject).upper())
    if level and _clean(level).lower() in ("graduate", "undergraduate"):
        where.append("c.level = ?")
        params.append(_clean(level).lower())
    if match:
        sql = (
            f"SELECT {', '.join('c.' + c.strip() for c in _COURSE_COLUMNS.split(','))} "
            "FROM courses_fts f JOIN courses c ON c.rowid = f.rowid WHERE courses_fts MATCH ? "
            + "".join(f" AND {w}" for w in where)
            + " ORDER BY bm25(courses_fts, 0.0, 10.0, 1.0) LIMIT ?"
        )
        return _rows(sql, [match, *params, limit])
    if where:
        sql = f"SELECT {_COURSE_COLUMNS} FROM courses c WHERE {' AND '.join(where)} ORDER BY number LIMIT ?"
        return _rows(sql, [*params, limit])
    return []


# ── faculty ───────────────────────────────────────────────────────────────────

_FACULTY_COLUMNS = "name, department, title, email, phone, office, research_interests, profile_url, website"
_DEPT_ALIASES = {
    "eecs": "eecs", "computer science": "eecs", "cs": "eecs", "electrical engineering": "eecs",
    "computer engineering": "eecs", "electrical engineering and computer science": "eecs",
    "math": "math", "mathematics": "math", "mechanical engineering": "mechanical_engineering",
}


def _dept_filter(department: Optional[str]) -> Tuple[str, List[str]]:
    if not department:
        return "", []
    d = _clean(department).lower()
    key = _DEPT_ALIASES.get(d)
    if key:
        return " AND f.department_key = ?", [key]
    like = f"%{d}%"
    return " AND (lower(f.department) LIKE ? OR f.department_key LIKE ?)", [like, like.replace(" ", "_")]


def find_faculty(
    name: Optional[str] = None,
    research_area: Optional[str] = None,
    department: Optional[str] = None,
    limit: int = 8,
    semantic_hits: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Faculty rows by name (every name word must match), or by research area,
    optionally within one department.

    A research-area search is full-text over research interests. When the caller
    passes semantic_hits (people from the faculty vector search, best first, each
    with "email" and/or "name"), they are matched to rows here and the two ranked
    lists are merged with reciprocal rank fusion, so "cybersecurity" also finds
    people listed only under "security". This module still makes no network calls:
    the vector search runs in app/structured/semantic.py."""
    limit = max(1, min(int(limit or 8), 25))
    dept_sql, dept_params = _dept_filter(department)
    cols = ", ".join("f." + c.strip() for c in _FACULTY_COLUMNS.split(","))
    if name:
        words = [w for w in re.findall(r"[a-z]+", _clean(name).lower()) if w not in ("dr", "prof", "professor")]
        if words:
            # Whole-word match on each name part, so "Li" finds Fengjun Li but not "Lisa".
            spaced = "(' ' || replace(replace(replace(lower(f.name), '-', ' '), '.', ' '), ',', ' ') || ' ')"
            conds = " AND ".join(f"{spaced} LIKE ?" for _ in words)
            rows = _rows(
                f"SELECT {cols} FROM faculty f WHERE {conds}{dept_sql} ORDER BY f.department_key = 'eecs' DESC, f.name LIMIT ?",
                [f"% {w} %" for w in words] + dept_params + [limit],
            )
            if rows:
                return rows
            # Fall back to the longest name word alone (typos in the other part).
            longest = max(words, key=len)
            return _rows(
                f"SELECT {cols} FROM faculty f WHERE lower(f.name) LIKE ?{dept_sql} ORDER BY f.name LIMIT ?",
                [f"%{longest}%"] + dept_params + [limit],
            )
    match = _fts_query(research_area)
    if match and not semantic_hits:
        sql = (
            f"SELECT {cols} FROM faculty_fts JOIN faculty f ON f.id = faculty_fts.rowid "
            f"WHERE faculty_fts MATCH ?{dept_sql} ORDER BY bm25(faculty_fts, 0.0, 5.0, 0.0) LIMIT ?"
        )
        return _rows(sql, [match] + dept_params + [limit])
    if research_area and semantic_hits:
        return _hybrid_faculty(match, semantic_hits, cols, dept_sql, dept_params, limit)
    if dept_sql:
        return _rows(f"SELECT {cols} FROM faculty f WHERE 1{dept_sql} ORDER BY f.name LIMIT ?", dept_params + [limit])
    return []



RRF_K = 60  # the usual reciprocal-rank-fusion constant; not tuned on any eval
_FUSION_POOL = 50


def _semantic_ranks(hits: Sequence[Dict[str, Any]], dept_sql: str, dept_params: List[str]) -> Dict[int, int]:
    """Row id -> rank (0 = best) for vector-search hits, matched by email, else by
    exact name. A person listed in two departments matches both rows."""
    ranks: Dict[int, int] = {}
    conn = connect()
    try:
        for rank, hit in enumerate(hits):
            email = _clean(hit.get("email")).lower()
            name = _clean(hit.get("name")).lower()
            ids: List[int] = []
            if email:
                ids = [r[0] for r in conn.execute(
                    f"SELECT f.id FROM faculty f WHERE lower(f.email) = ?{dept_sql}", [email] + dept_params)]
            if not ids and name:
                ids = [r[0] for r in conn.execute(
                    f"SELECT f.id FROM faculty f WHERE lower(f.name) = ?{dept_sql}", [name] + dept_params)]
            for i in ids:
                ranks.setdefault(i, rank)
    finally:
        conn.close()
    return ranks


def _hybrid_faculty(match: Optional[str], hits: Sequence[Dict[str, Any]], cols: str,
                    dept_sql: str, dept_params: List[str], limit: int) -> List[Dict[str, Any]]:
    keyword: Dict[int, int] = {}
    if match:
        sql = (
            f"SELECT f.id FROM faculty_fts JOIN faculty f ON f.id = faculty_fts.rowid "
            f"WHERE faculty_fts MATCH ?{dept_sql} ORDER BY bm25(faculty_fts, 0.0, 5.0, 0.0) LIMIT ?"
        )
        conn = connect()
        try:
            for rank, (row_id,) in enumerate(conn.execute(sql, [match] + dept_params + [_FUSION_POOL])):
                keyword[row_id] = rank
        finally:
            conn.close()
    semantic = _semantic_ranks(hits, dept_sql, dept_params)
    big = len(keyword) + len(semantic) + 1

    def key(row_id: int) -> Tuple[float, int, int]:
        score = sum(1.0 / (RRF_K + 1 + r[row_id]) for r in (keyword, semantic) if row_id in r)
        return (-score, keyword.get(row_id, big), semantic.get(row_id, big))

    order = sorted(set(keyword) | set(semantic), key=key)[:limit]
    if not order:
        return []
    marks = ",".join("?" for _ in order)
    rows = {r["_id"]: r for r in _rows(f"SELECT f.id AS _id, {cols} FROM faculty f WHERE f.id IN ({marks})", order)}
    out = []
    for row_id in order:
        row = rows[row_id]
        row.pop("_id")
        row["matched_by"] = "+".join(n for n, r in (("keyword", keyword), ("semantic", semantic)) if row_id in r)
        out.append(row)
    return out

# ── tuition ───────────────────────────────────────────────────────────────────

_CAREERS = {
    "undergraduate": "undergraduate", "undergrad": "undergraduate", "ug": "undergraduate",
    "graduate": "graduate", "grad": "graduate", "masters": "graduate", "phd": "graduate", "doctoral": "graduate",
    "law": "law_school", "law_school": "law_school", "pharmd": "pharmd", "pharmacy": "pharmd",
}
_RESIDENCY = {
    "resident": "resident", "in-state": "resident", "in_state": "resident", "instate": "resident", "kansas": "resident",
    "non_resident": "non_resident", "non-resident": "non_resident", "nonresident": "non_resident",
    "out-of-state": "non_resident", "out_of_state": "non_resident", "international": "non_resident",
}


def _career(value: Optional[str]) -> Optional[str]:
    v = _clean(value).lower().replace(" ", "_")
    return _CAREERS.get(v) or _CAREERS.get(v.replace("_", "")) or (v or None)


def _residency(value: Optional[str]) -> Optional[str]:
    v = _clean(value).lower().replace(" ", "-")
    return _RESIDENCY.get(v) or _RESIDENCY.get(v.replace("-", "_")) or (v.replace("-", "_") or None)


def _fee_for(fee_rows: List[Dict[str, Any]], hours: float) -> Optional[Dict[str, Any]]:
    for r in fee_rows:
        if hours >= r["min_hours"] and (r["max_hours"] is None or hours <= r["max_hours"]):
            return r
    return None


def tuition_estimate(rate: Dict[str, Any], hours: float, term: str = "fall_spring",
                     school: Optional[str] = None) -> List[Dict[str, Any]]:
    """Line items for `hours` credit hours at one base rate: tuition, the mandatory
    fees whose bracket applies, the school's course fee, and the total."""
    lines: List[Dict[str, Any]] = []
    tuition = round(rate["per_credit_hour"] * hours, 2)
    lines.append({"item": "Base tuition", "calculation": f"{hours:g} credit hours x {rate['per_credit_hour_text']}",
                  "amount": tuition})
    fees = _rows("SELECT * FROM mandatory_fees WHERE (career = ? OR career = 'all') AND (term = ? OR term = 'all') "
                 "ORDER BY fee, min_hours", [rate["career"], term])
    by_fee: Dict[str, List[Dict[str, Any]]] = {}
    for f in fees:
        by_fee.setdefault(f["fee"], []).append(f)
    for fee, rows in by_fee.items():
        f = _fee_for(rows, hours)
        if not f:
            continue
        amount = round(f["amount"] * hours, 2) if f["basis"] == "per_credit_hour" else f["amount"]
        calc = f"{hours:g} x {f['text']}" if f["basis"] == "per_credit_hour" else f["text"]
        lines.append({"item": build_db.humanize(fee), "calculation": calc, "amount": amount})
    if school:
        cf = _rows("SELECT * FROM college_fees WHERE school LIKE ? ORDER BY length(school) LIMIT 1",
                   [f"%{_clean(school).lower().replace(' ', '_')}%"])
        if cf and cf[0]["per_credit_hour"]:
            lines.append({"item": f"{build_db.humanize(cf[0]['school'])} course fee",
                          "calculation": f"{hours:g} x {cf[0]['text']}",
                          "amount": round(cf[0]["per_credit_hour"] * hours, 2)})
    lines.append({"item": "Estimated total", "calculation": "sum of the lines above",
                  "amount": round(sum(l["amount"] for l in lines), 2)})
    return lines


def get_tuition(
    career: Optional[str] = None,
    residency: Optional[str] = None,
    credit_hours: Optional[float] = None,
    term: str = "fall_spring",
    school: Optional[str] = None,
    campus: Optional[str] = None,
    topic: Optional[str] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Base rates (filtered), mandatory fees, an estimate when credit_hours and a
    single rate are known, and tuition facts matching `topic`."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    where, params = [], []
    c, r = _career(career), _residency(residency)
    if c:
        where.append("career = ?")
        params.append(c)
    if r:
        where.append("residency = ?")
        params.append(r)
    if campus:
        where.append("campus LIKE ?")
        params.append(f"%{_clean(campus).lower().replace(' ', '_')}%")
    else:
        where.append("campus = 'lawrence_edwards_campus'")
    rates = _rows("SELECT campus, career, residency, per_credit_hour, per_credit_hour_text, annual_estimate_text, "
                  f"academic_year, note FROM tuition_rates WHERE {' AND '.join(where)}", params)
    out["rates"] = rates
    term = "summer" if "summer" in _clean(term).lower() else "fall_spring"
    fee_where = "WHERE career IN (?, 'all')" if c else ""
    out["mandatory_fees"] = _rows(
        f"SELECT fee, career, term, min_hours, max_hours, text FROM mandatory_fees {fee_where} ORDER BY fee, career, term, min_hours",
        [c] if c else [],
    )
    if credit_hours and len(rates) == 1:
        out["estimate"] = tuition_estimate(rates[0], float(credit_hours), term, school)
    if school:
        out["college_fees"] = _rows("SELECT school, text FROM college_fees WHERE school LIKE ?",
                                    [f"%{_clean(school).lower().replace(' ', '_')}%"])
    if topic:
        score, words = _like_score(["section", "item", "value"], terms(topic))
        if words:
            out["facts"] = _rows(f"SELECT section, item, value, {score} AS score FROM tuition_items "
                                 f"WHERE {score} > 0 ORDER BY score DESC, rowid LIMIT 12", words + words)
            for f in out["facts"]:
                f.pop("score", None)
    return out


# ── housing ───────────────────────────────────────────────────────────────────

_HOUSING_CATEGORIES = {
    "residence_hall": "residence_hall", "residence": "residence_hall", "dorm": "residence_hall", "dorms": "residence_hall",
    "scholarship_hall": "scholarship_hall", "scholarship": "scholarship_hall",
    "apartment": "apartment", "apartments": "apartment",
}


def get_housing(
    name: Optional[str] = None,
    category: Optional[str] = None,
    max_annual: Optional[float] = None,
    topic: Optional[str] = None,
    limit: int = 25,
) -> Dict[str, List[Dict[str, Any]]]:
    """Room rates (cheapest first) filtered by hall name / category / price, and
    housing facts (deadlines, contacts, policies) matching `topic`."""
    limit = max(1, min(int(limit or 25), 60))
    out: Dict[str, List[Dict[str, Any]]] = {}
    where, params = [], []
    if name:
        words = [w for w in terms(name) if w not in ("hall", "halls")]
        for w in words:
            where.append("lower(name) LIKE ?")
            params.append(f"%{w}%")
    if category:
        cat = _HOUSING_CATEGORIES.get(_clean(category).lower().replace(" ", "_").rstrip("s")) or \
            _HOUSING_CATEGORIES.get(_clean(category).lower().replace(" ", "_"))
        if cat:
            where.append("category = ?")
            params.append(cat)
    if max_annual:
        where.append("annual <= ?")
        params.append(float(max_annual))
    sql = ("SELECT name, category, room_type, annual_text, semester_text, bath, note, academic_year FROM housing_rates"
           + (f" WHERE {' AND '.join(where)}" if where else "") + " ORDER BY annual, name LIMIT ?")
    if name or category or max_annual or not topic:
        out["rates"] = _rows(sql, params + [limit])
    if topic:
        score, words = _like_score(["section", "item", "value"], terms(topic))
        if words:
            facts = _rows(f"SELECT section, item, value, {score} AS score FROM housing_info "
                          f"WHERE {score} > 0 ORDER BY score DESC, rowid LIMIT 12", words + words)
            for f in facts:
                f.pop("score", None)
            out["facts"] = facts
    return out


# ── academic calendar ─────────────────────────────────────────────────────────

_SEASONS = ("fall", "spring", "summer", "winter")
_EVENT_SYNONYMS = {
    "start": ["first day of classes"], "starts": ["first day of classes"], "begin": ["first day of classes"],
    "begins": ["first day of classes"], "beginning": ["first day of classes"], "first": ["first day"],
    "end": ["last day of classes"], "ends": ["last day of classes"], "last": ["last day"],
    "final": ["finals"], "finals": ["finals"], "exam": ["finals"], "exams": ["finals"],
    "drop": ["drop"], "withdraw": ["withdraw"], "refund": ["refund"], "break": ["break"],
    "holiday": ["holiday"], "graduation": ["graduation", "commencement"], "commencement": ["commencement"],
    "add": ["add"], "census": ["census"], "enroll": ["enrollment"], "enrollment": ["enrollment"],
}


def semester_id(text: Optional[str]) -> Optional[str]:
    """"Spring 2026", "spring_2026", "spring '26" → "spring_2026"."""
    t = _clean(text).lower()
    season = next((s for s in _SEASONS if s in t), None)
    year = re.search(r"(20\d{2})", t) or re.search(r"'?(\d{2})\b", t)
    if not season:
        return None
    if not year:
        return season
    y = year.group(1)
    return f"{season}_{y if len(y) == 4 else '20' + y}"


def get_academic_dates(semester: Optional[str] = None, event: Optional[str] = None, limit: int = 30) -> List[Dict[str, Any]]:
    """Calendar rows for a semester (all of them, key dates first) or the rows
    whose event matches `event`, optionally within one semester."""
    limit = max(1, min(int(limit or 30), 80))
    where, params = [], []
    # "spring break" with no semester given still means the spring semester(s).
    sid = semester_id(semester) or semester_id(event)
    if sid:
        if "_" in sid:
            where.append("semester_id = ?")
            params.append(sid)
        else:
            where.append("semester_id LIKE ?")
            params.append(f"{sid}%")
    cols = "semester, category, event, date_text, date_iso, url"
    words: List[str] = []
    for t in terms(event):
        if re.fullmatch(r"\d+", t) or t in _SEASONS:
            continue
        for w in [t] + _EVENT_SYNONYMS.get(t, []):
            if w not in words:
                words.append(w)
    if words:
        # A word in the event name counts double; one in the category or date text once.
        ev, ev_params = _like_score(["event"], words)
        rest, rest_params = _like_score(["category", "date_text"], words)
        score = f"(2 * {ev} + {rest})"
        sql = (f"SELECT {cols}, {score} AS score FROM calendar_events WHERE {score} > 0"
               + "".join(f" AND {w}" for w in where) + " ORDER BY score DESC, rowid LIMIT ?")
        rows = _rows(sql, ev_params + rest_params + ev_params + rest_params + params + [limit])
        if rows:
            # Keep the best matches only: within 2 points of the top score.
            top = rows[0]["score"]
            rows = [r for r in rows if r["score"] >= top - 2][:12]
            for r in rows:
                r.pop("score", None)
            return rows
    if not where:
        return []
    return _rows(f"SELECT {cols} FROM calendar_events WHERE {' AND '.join(where)} ORDER BY rowid LIMIT ?", params + [limit])
