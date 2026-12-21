import pytest

from app.structured import build_db, store
from tests.structured.fixtures import write_data_dir


@pytest.fixture
def data_dir(tmp_path):
    return write_data_dir(tmp_path / "data")


@pytest.fixture
def db(tmp_path, data_dir, monkeypatch):
    """A structured database built from the fixture JSON; store.* reads it."""
    path = tmp_path / "babyjay.db"
    build_db.build(data_dir, path)
    monkeypatch.setenv("BABYJAY_STRUCTURED_DB", str(path))
    monkeypatch.setattr(store, "_CHECKED", {})
    return path
