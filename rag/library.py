"""Collections: separate, named document sets (e.g. "Notes", "Papers").

Each collection has its own folder under index/ with its own vectors, so a
question only searches the collection you picked.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

ROOT = "index"
DEFAULT = "default"


def sanitize(name: str) -> str:
    """Make a safe folder name (also blocks path tricks like '../')."""
    clean = re.sub(r"[^A-Za-z0-9_\-]+", "_", name.strip()).strip("_")[:40]
    if not clean:
        raise ValueError("Collection names need at least one letter or number.")
    return clean


def path_for(name: str, root: str = ROOT) -> str:
    return str(Path(root) / sanitize(name))


def migrate_legacy(root: str = ROOT) -> bool:
    """Older versions stored one index directly in index/. Move it into 'default'."""
    base = Path(root)
    old_meta, old_emb = base / "chunks.json", base / "embeddings.npy"
    dest = base / DEFAULT
    if old_meta.exists() and old_emb.exists() and not dest.exists():
        dest.mkdir(parents=True)
        shutil.move(str(old_meta), str(dest / "chunks.json"))
        shutil.move(str(old_emb), str(dest / "embeddings.npy"))
        return True
    return False


def list_collections(root: str = ROOT) -> list[str]:
    base = Path(root)
    names = sorted(p.name for p in base.iterdir() if p.is_dir()) if base.exists() else []
    if DEFAULT not in names:
        names.insert(0, DEFAULT)
    return names


def create(name: str, root: str = ROOT) -> str:
    clean = sanitize(name)
    (Path(root) / clean).mkdir(parents=True, exist_ok=True)
    return clean


def delete(name: str, root: str = ROOT) -> None:
    shutil.rmtree(Path(root) / sanitize(name), ignore_errors=True)
