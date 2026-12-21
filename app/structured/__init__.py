"""
Structured KU data in SQLite, for exact lookups.

Much of what BabyJay answers is tabular: course credits and prerequisites,
tuition per credit hour, housing rates, faculty emails and offices, calendar
dates. Embedding those rows and retrieving them by similarity is lossy (a
two-part question fills the top 5 with one topic). This package loads them
into a local SQLite database so tools can return the exact rows.

    build_db.py   python -m app.structured.build_db   rebuild data/structured/babyjay.db
    store.py      read-only queries over that database (one function per tool)

The database is generated from data/ (which is not in git), so it is not in git
either. store.connect() rebuilds it when it is missing or older than its sources.
"""
