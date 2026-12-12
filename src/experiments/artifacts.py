import hashlib
import json
from pathlib import Path

import torch


def hash_file(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def hash_json(value: object) -> str:
    """Return a stable digest of JSON-compatible data."""
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def read_json(path: Path) -> dict:
    """Read a saved JSON object."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    """Atomically save JSON-compatible experiment metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def save_checkpoint(path: Path, value: dict) -> None:
    """Atomically save a local PyTorch checkpoint."""
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def checkpoint_filename(
    model_name: str, config_id: str, seed: int, kind: str
) -> str:
    """Return a self-identifying checkpoint filename for one training run."""
    return f"{model_name}_{config_id}_seed{seed}_{kind}.pt"
