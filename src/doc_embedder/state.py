"""Estado local de sincronización (SQLite).

Guarda, por ruta, el hash del contenido indexado en Qdrant. Permite reanudar
y hacer ingestas incrementales: solo se procesan ficheros nuevos o modificados,
y se eliminan de Qdrant los que ya no existen en disco.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path       TEXT PRIMARY KEY,
    blake3     TEXT NOT NULL,
    chunks     INTEGER NOT NULL,
    indexed_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS files_blake3 ON files(blake3);
"""


class StateDB:
    def __init__(self, path: str | Path):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Se usa desde varios hilos de embedding: una conexión protegida por lock.
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(SCHEMA)

    def get_hash(self, path: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT blake3 FROM files WHERE path=?", (path,)).fetchone()
        return row[0] if row else None

    def mark_indexed(self, path: str, blake3: str, chunks: int) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO files(path, blake3, chunks, indexed_at) VALUES(?, ?, ?, ?) "
                "ON CONFLICT(path) DO UPDATE SET blake3=excluded.blake3, "
                "chunks=excluded.chunks, indexed_at=excluded.indexed_at",
                (path, blake3, chunks, time.time()),
            )
            self._conn.commit()

    def remove(self, path: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM files WHERE path=?", (path,))
            self._conn.commit()

    def paths(self) -> set[str]:
        with self._lock:
            return {row[0] for row in self._conn.execute("SELECT path FROM files")}

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM files")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
