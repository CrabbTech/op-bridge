"""The API keys, read from the owner-only secrets.env at the moment one is used, and from nowhere else: the environment is
inherited by every program the bridge starts. Standard library only: gemini.py also runs in a process of its own."""
from __future__ import annotations

from pathlib import Path


def read_key(home: str | Path, name: str) -> str | None:
    """What is saved as `name`, or None. A new key works at once."""
    try:
        lines = (Path(home) / "secrets.env").read_text().splitlines()
    except FileNotFoundError:
        lines = []
    except (OSError, UnicodeError):
        raise RuntimeError("Cannot read op-bridge secrets.env") from None
    saved = None
    for line in lines:
        key, separator, value = line.strip().partition("=")
        if separator and key.strip() == name:
            saved = value.strip().strip('"').strip("'")
    return saved or None
