from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Iterable

from .config import DB_PATH


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class FingerprintDB:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tracks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    artist TEXT NOT NULL DEFAULT '',
                    soundcloud_url TEXT DEFAULT '',
                    artwork_url TEXT DEFAULT '',
                    duration_sec REAL DEFAULT 0.0,
                    source_type TEXT NOT NULL DEFAULT 'upload',
                    fingerprint_count INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_tracks_sc_url
                    ON tracks(soundcloud_url);

                CREATE TABLE IF NOT EXISTS fingerprints (
                    hash INTEGER NOT NULL,
                    track_id INTEGER NOT NULL,
                    offset INTEGER NOT NULL,
                    FOREIGN KEY (track_id) REFERENCES tracks(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_fp_hash
                    ON fingerprints(hash);

                CREATE INDEX IF NOT EXISTS idx_fp_track
                    ON fingerprints(track_id);

                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_name TEXT NOT NULL DEFAULT '',
                    matched INTEGER NOT NULL DEFAULT 0,
                    method TEXT NOT NULL DEFAULT 'none',
                    title TEXT DEFAULT '',
                    artist TEXT DEFAULT '',
                    soundcloud_url TEXT DEFAULT '',
                    artwork_url TEXT DEFAULT '',
                    confidence REAL DEFAULT 0.0,
                    offset_sec REAL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                );
                """
            )

    def find_track_by_url(self, soundcloud_url: str) -> dict[str, Any] | None:
        if not soundcloud_url:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tracks WHERE soundcloud_url = ? LIMIT 1",
                (soundcloud_url,),
            ).fetchone()
            return dict(row) if row else None

    def add_track_with_fingerprints(
        self,
        *,
        title: str,
        artist: str,
        soundcloud_url: str,
        artwork_url: str,
        duration_sec: float,
        source_type: str,
        fingerprints: list[tuple[int, int]],
        replace_existing_url: bool = True,
    ) -> dict[str, Any]:
        with self._connect() as conn:
            if replace_existing_url and soundcloud_url:
                conn.execute(
                    "DELETE FROM tracks WHERE soundcloud_url = ?",
                    (soundcloud_url,),
                )

            cur = conn.execute(
                """
                INSERT INTO tracks
                    (title, artist, soundcloud_url, artwork_url, duration_sec,
                     source_type, fingerprint_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    title.strip() or "مقطع بدون عنوان",
                    artist.strip(),
                    soundcloud_url.strip(),
                    artwork_url.strip(),
                    round(float(duration_sec or 0.0), 1),
                    source_type,
                    len(fingerprints),
                    _utc_now(),
                ),
            )
            track_id = int(cur.lastrowid)

            if fingerprints:
                conn.executemany(
                    "INSERT INTO fingerprints (hash, track_id, offset) VALUES (?, ?, ?)",
                    ((int(h), track_id, int(off)) for h, off in fingerprints),
                )

            row = conn.execute(
                "SELECT * FROM tracks WHERE id = ?",
                (track_id,),
            ).fetchone()
            return dict(row)

    def query_fingerprints(self, hash_values: Iterable[int]) -> list[tuple[int, int, int]]:
        unique_hashes = list({int(h) for h in hash_values})
        if not unique_hashes:
            return []

        results: list[tuple[int, int, int]] = []
        chunk_size = 500
        with self._connect() as conn:
            for i in range(0, len(unique_hashes), chunk_size):
                chunk = unique_hashes[i : i + chunk_size]
                placeholders = ",".join("?" * len(chunk))
                rows = conn.execute(
                    f"SELECT hash, track_id, offset FROM fingerprints WHERE hash IN ({placeholders})",
                    chunk,
                ).fetchall()
                results.extend((row[0], row[1], row[2]) for row in rows)
        return results

    def list_tracks(self, search: str = "") -> list[dict[str, Any]]:
        with self._connect() as conn:
            if search.strip():
                like = f"%{search.strip()}%"
                rows = conn.execute(
                    """
                    SELECT * FROM tracks
                    WHERE title LIKE ? OR artist LIKE ? OR soundcloud_url LIKE ?
                    ORDER BY id DESC
                    """,
                    (like, like, like),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM tracks ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

    def get_tracks_by_ids(self, track_ids: list[int]) -> dict[int, dict[str, Any]]:
        if not track_ids:
            return {}
        placeholders = ",".join("?" * len(track_ids))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM tracks WHERE id IN ({placeholders})",
                track_ids,
            ).fetchall()
            return {int(r["id"]): dict(r) for r in rows}

    def delete_track(self, track_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM tracks WHERE id = ?", (track_id,))
            return cur.rowcount > 0

    def get_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            tracks_row = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(duration_sec), 0) AS dur, "
                "COALESCE(SUM(fingerprint_count), 0) AS fps FROM tracks"
            ).fetchone()
            history_row = conn.execute("SELECT COUNT(*) AS cnt FROM history").fetchone()
            return {
                "track_count": int(tracks_row["cnt"]),
                "total_duration_sec": round(float(tracks_row["dur"]), 1),
                "total_fingerprints": int(tracks_row["fps"]),
                "history_count": int(history_row["cnt"]),
            }

    def add_history(
        self,
        *,
        query_name: str,
        matched: bool,
        method: str,
        title: str = "",
        artist: str = "",
        soundcloud_url: str = "",
        artwork_url: str = "",
        confidence: float = 0.0,
        offset_sec: float = 0.0,
    ) -> dict[str, Any]:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO history
                    (query_name, matched, method, title, artist, soundcloud_url,
                     artwork_url, confidence, offset_sec, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    query_name[:180],
                    1 if matched else 0,
                    method,
                    title[:200],
                    artist[:160],
                    soundcloud_url,
                    artwork_url,
                    round(float(confidence), 3),
                    round(float(offset_sec), 1),
                    _utc_now(),
                ),
            )
            row = conn.execute(
                "SELECT * FROM history WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
            return dict(row)

    def list_history(self, limit: int = 40) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM history ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            result = []
            for r in rows:
                d = dict(r)
                d["matched"] = bool(d["matched"])
                result.append(d)
            return result

    def clear_history(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM history")
