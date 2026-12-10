"""SQLite store for parent sections: one copy of each section's full text.

Children in Qdrant only carry a ``parent_id``. At query time the retriever
loads the full section from here. In production the same table would live in
Postgres (or a key-value store such as Redis); only the connection changes.
"""

import sqlite3
from pathlib import Path

from .models import Parent

SCHEMA = """
CREATE TABLE parents (
    parent_id     TEXT PRIMARY KEY,
    document_id   TEXT NOT NULL,
    title         TEXT NOT NULL,
    heading_path  TEXT NOT NULL,
    section_index INTEGER NOT NULL,
    text          TEXT NOT NULL,   -- clean text: injection paragraphs removed
    source_path   TEXT NOT NULL,
    quarantined_paragraphs INTEGER NOT NULL DEFAULT 0
)
"""
COLUMNS = (
    "parent_id", "document_id", "title", "heading_path",
    "section_index", "text", "source_path", "quarantined_paragraphs",
)


class ParentStore:
    def __init__(self, path: Path | None = None) -> None:
        """``path=None`` keeps the database in memory (tests, comparisons)."""

        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(":memory:" if path is None else str(path))

    def rebuild(self, parents: list[Parent]) -> None:
        """Replace all rows, so removed source sections cannot linger."""

        with self._db:
            self._db.execute("DROP TABLE IF EXISTS parents")
            self._db.execute(SCHEMA)
            self._db.executemany(
                f"INSERT INTO parents VALUES ({', '.join('?' * len(COLUMNS))})",
                [tuple(getattr(p, c) for c in COLUMNS) for p in parents],
            )

    def get_many(self, parent_ids: list[str]) -> list[Parent]:
        """Return parents in the order of ``parent_ids``; unknown IDs raise."""

        if not parent_ids:
            return []
        rows = self._db.execute(
            f"SELECT {', '.join(COLUMNS)} FROM parents "
            f"WHERE parent_id IN ({', '.join('?' * len(parent_ids))})",
            parent_ids,
        ).fetchall()
        found = {row[0]: Parent(*row) for row in rows}
        missing = [pid for pid in parent_ids if pid not in found]
        if missing:
            raise KeyError(f"Unknown parent IDs: {missing}")
        return [found[pid] for pid in parent_ids]

    def count(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM parents").fetchone()[0]

    def close(self) -> None:
        self._db.close()
