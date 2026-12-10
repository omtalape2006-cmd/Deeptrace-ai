"""Shared deterministic artifacts and safe output handling."""

from pathlib import Path
import csv
import hashlib
import json
import os
import tempfile
from .pipeline import PipelineError


def digest_json(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def prepared_manifest_digest(path):
    """Hash reproducible provenance; elapsed wall time is observational metadata."""
    value = json.loads(Path(path).read_text())
    value.pop("elapsed_s", None)
    return digest_json(value)


def fresh_directory(path):
    path = Path(path)
    if path.exists():
        raise PipelineError(
            "output_exists", f"Output already exists: {path}; choose a fresh directory"
        )
    path.mkdir(parents=True)
    return path


def atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, suffix=".tmp", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def write_csv(path, rows, columns):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))
