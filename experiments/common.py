"""Artifact I/O and paths, with no model or experiment dependencies."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def atomic_save(path, value, *, compact=False):
    """Preserve both historical encodings: compact corpus and indented reports."""
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    options = {"separators": (",", ":")} if compact else {"indent": 2}
    temporary.write_text(json.dumps(value, **options) + "\n")
    temporary.replace(path)


def save(path, value):
    atomic_save(path, value)


def save_compact(path, value):
    atomic_save(path, value, compact=True)
