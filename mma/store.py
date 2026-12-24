"""SQLite metadata store plus brute-force cosine search over float32 BLOBs."""
from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    file_size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    page_count INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    indexed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_paper_chunks_paper
    ON paper_chunks(paper_id);
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE,
    file_size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    embedding BLOB NOT NULL,
    indexed_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _vector_to_blob(vector: np.ndarray) -> bytes:
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(array)):
        raise ValueError("embedding contains a non-finite value")
    return array.astype("<f4", copy=False).tobytes()


def _blob_to_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype="<f4").astype(np.float32, copy=True)


def make_snippet(text: str, query: str | None = None, max_chars: int = 420) -> str:
    """Collapse whitespace and optionally center an excerpt on a query word."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    start = 0
    if query:
        terms = sorted(set(re.findall(r"[A-Za-z0-9]{4,}", query.lower())), key=len, reverse=True)
        lowered = collapsed.lower()
        positions = [lowered.find(term) for term in terms if lowered.find(term) >= 0]
        if positions:
            pos = min(positions)
            # Leave a small lead-in, but keep the matched term inside the
            # window even when max_chars is short.
            lead = min(120, max_chars // 3)
            start = max(0, pos - lead)
            space = collapsed.find(" ", start)
            if space != -1 and space < pos:
                start = space + 1
    end = min(len(collapsed), start + max_chars)
    snippet = collapsed[start:end].strip()
    if start > 0:
        snippet = "…" + snippet
    if end < len(collapsed):
        snippet += "…"
    return snippet


class LibraryStore:
    """A small local SQLite repository. All paths stored here are absolute."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA busy_timeout = 5000")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "LibraryStore":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # ---- papers ---------------------------------------------------------
    def paper_state(self, path: str | Path) -> dict | None:
        row = self.conn.execute(
            "SELECT id, path, title, file_size, mtime_ns, page_count, chunk_count, indexed_at "
            "FROM papers WHERE path = ?",
            (str(path),),
        ).fetchone()
        return dict(row) if row else None

    def all_paper_paths(self) -> list[str]:
        rows = self.conn.execute("SELECT path FROM papers ORDER BY path").fetchall()
        return [row["path"] for row in rows]

    def replace_paper(
        self,
        path: str | Path,
        title: str,
        file_size: int,
        mtime_ns: int,
        page_count: int,
        page_numbers: list[int],
        texts: list[str],
        embeddings: np.ndarray,
    ) -> int:
        """Insert or replace one paper and all of its page-labeled chunks."""
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if len(texts) != len(page_numbers) or len(texts) != len(embeddings):
            raise ValueError("texts, page_numbers and embeddings must have equal length")
        if len(texts) == 0:
            raise ValueError("a paper must contain at least one chunk")
        path = str(path)
        with self.conn:
            old = self.conn.execute("SELECT id FROM papers WHERE path = ?", (path,)).fetchone()
            if old is not None:
                self.conn.execute("DELETE FROM paper_chunks WHERE paper_id = ?", (old["id"],))
                self.conn.execute("DELETE FROM papers WHERE id = ?", (old["id"],))
            cur = self.conn.execute(
                "INSERT INTO papers(path, title, file_size, mtime_ns, page_count, chunk_count, indexed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (path, title, int(file_size), int(mtime_ns), int(page_count), len(texts), _now()),
            )
            paper_id = int(cur.lastrowid)
            self.conn.executemany(
                "INSERT INTO paper_chunks(paper_id, page_number, chunk_index, text, embedding) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (paper_id, int(page), int(index), text, _vector_to_blob(vector))
                    for page, index, text, vector in zip(page_numbers, range(10**9), texts, embeddings)
                ],
            )
        return paper_id

    def chunk_embeddings(self, paper_id: int) -> np.ndarray:
        rows = self.conn.execute(
            "SELECT embedding FROM paper_chunks WHERE paper_id = ? ORDER BY page_number, chunk_index, id",
            (int(paper_id),),
        ).fetchall()
        if not rows:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack([_blob_to_vector(row["embedding"]) for row in rows]).astype(np.float32)

    def chunk_texts(self, paper_id: int) -> list[str]:
        rows = self.conn.execute(
            "SELECT text FROM paper_chunks WHERE paper_id = ? ORDER BY page_number, chunk_index, id",
            (int(paper_id),),
        ).fetchall()
        return [row["text"] for row in rows]

    def rename_paper_path(self, old_path: str | Path, new_path: str | Path) -> None:
        with self.conn:
            cur = self.conn.execute(
                "UPDATE papers SET path = ? WHERE path = ?", (str(new_path), str(old_path))
            )
        if cur.rowcount == 0:
            raise KeyError(f"paper is not indexed: {old_path}")

    def search_papers(
        self, query_vector: np.ndarray, top_k: int = 5, query: str | None = None
    ) -> list[dict]:
        """Return at most top_k papers; one best matching chunk represents each paper."""
        if top_k <= 0:
            return []
        vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            raise ValueError("query vector is empty")
        vector = vector / norm
        rows = self.conn.execute(
            "SELECT c.id AS chunk_id, c.paper_id, c.page_number, c.chunk_index, c.text, c.embedding, "
            "p.path, p.title, p.page_count FROM paper_chunks c "
            "JOIN papers p ON p.id = c.paper_id ORDER BY c.id"
        ).fetchall()
        if not rows:
            return []
        matrix = np.frombuffer(b"".join(row["embedding"] for row in rows), dtype="<f4").reshape(
            len(rows), vector.size
        )
        scores = matrix @ vector
        order = np.argsort(-scores)
        seen: set[int] = set()
        results: list[dict] = []
        for index in order:
            row = rows[int(index)]
            paper_id = int(row["paper_id"])
            if paper_id in seen:
                continue
            seen.add(paper_id)
            results.append(
                {
                    "paper_id": paper_id,
                    "path": row["path"],
                    "title": row["title"],
                    "score": float(scores[int(index)]),
                    "page": int(row["page_number"]),
                    "chunk_index": int(row["chunk_index"]),
                    "chunk_id": int(row["chunk_id"]),
                    "page_count": int(row["page_count"]),
                    "snippet": make_snippet(row["text"], query),
                }
            )
            if len(results) >= top_k:
                break
        return results

    # ---- images ---------------------------------------------------------
    def image_state(self, path: str | Path) -> dict | None:
        row = self.conn.execute(
            "SELECT id, path, file_size, mtime_ns, width, height, indexed_at FROM images WHERE path = ?",
            (str(path),),
        ).fetchone()
        return dict(row) if row else None

    def upsert_image(
        self,
        path: str | Path,
        file_size: int,
        mtime_ns: int,
        width: int,
        height: int,
        embedding: np.ndarray,
    ) -> int:
        with self.conn:
            self.conn.execute(
                "INSERT INTO images(path, file_size, mtime_ns, width, height, embedding, indexed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(path) DO UPDATE SET file_size=excluded.file_size, "
                "mtime_ns=excluded.mtime_ns, width=excluded.width, height=excluded.height, "
                "embedding=excluded.embedding, indexed_at=excluded.indexed_at",
                (
                    str(path), int(file_size), int(mtime_ns), int(width), int(height),
                    _vector_to_blob(embedding), _now(),
                ),
            )
            row = self.conn.execute("SELECT id FROM images WHERE path = ?", (str(path),)).fetchone()
        return int(row["id"])

    def search_images(self, query_vector: np.ndarray, top_k: int = 5) -> list[dict]:
        if top_k <= 0:
            return []
        vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            raise ValueError("query vector is empty")
        vector = vector / norm
        rows = self.conn.execute(
            "SELECT path, width, height, embedding FROM images ORDER BY id"
        ).fetchall()
        if not rows:
            return []
        matrix = np.frombuffer(b"".join(row["embedding"] for row in rows), dtype="<f4").reshape(
            len(rows), vector.size
        )
        scores = matrix @ vector
        order = np.argsort(-scores)[:top_k]
        return [
            {
                "path": rows[int(index)]["path"],
                "score": float(scores[int(index)]),
                "width": int(rows[int(index)]["width"]),
                "height": int(rows[int(index)]["height"]),
            }
            for index in order
        ]

    # ---- summary --------------------------------------------------------
    def stats(self) -> dict:
        paper_row = self.conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(chunk_count), 0) AS chunks FROM papers"
        ).fetchone()
        image_row = self.conn.execute("SELECT COUNT(*) AS n FROM images").fetchone()
        return {
            "papers": int(paper_row["n"]),
            "chunks": int(paper_row["chunks"]),
            "images": int(image_row["n"]),
            "db_bytes": self.path.stat().st_size if self.path.exists() else 0,
        }
