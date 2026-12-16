"""Hash de contenido de ficheros (BLAKE3), usado para detectar cambios."""

from __future__ import annotations

from pathlib import Path

from blake3 import blake3

CHUNK = 1 << 20  # 1 MiB


def hash_file(path: str | Path) -> str:
    """Devuelve el hash BLAKE3 en hexadecimal leyendo el fichero por bloques."""
    h = blake3()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()
