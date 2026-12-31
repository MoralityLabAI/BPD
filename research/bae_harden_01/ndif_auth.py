#!/usr/bin/env python3
"""Headless NDIF API key loader for BAE-HARDEN-01 (never prints or commits credentials)."""
from __future__ import annotations

import os
import re
from pathlib import Path

_UUID_RE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    re.IGNORECASE,
)


def load_ndif_api_key() -> str:
    """Resolve NDIF API key from NDIF_API_KEY env var or NDIF_KEY_FILE / Desktop/NDIF.txt."""
    env_key = os.environ.get("NDIF_API_KEY", "").strip()
    if env_key:
        m = _UUID_RE.search(env_key)
        return m.group(0) if m else env_key

    candidates: list[Path] = []
    if os.environ.get("NDIF_KEY_FILE"):
        candidates.append(Path(os.environ["NDIF_KEY_FILE"]))
    home = Path.home()
    candidates.extend([home / "OneDrive" / "Desktop" / "NDIF.txt", home / "Desktop" / "NDIF.txt"])
    for path in candidates:
        if path.exists():
            txt = path.read_text(encoding="utf-8", errors="ignore")
            m = _UUID_RE.search(txt)
            if m:
                return m.group(0)
    raise RuntimeError("NDIF API key not found. Set NDIF_API_KEY or NDIF_KEY_FILE.")


def configure_ndif() -> None:
    """Configure nnsight.CONFIG in-memory without printing credentials."""
    from nnsight import CONFIG

    key = load_ndif_api_key()
    CONFIG.API.APIKEY = key
    os.environ["NDIF_API_KEY"] = key
