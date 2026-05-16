"""Checkpoint save/load utilities for resumable optimization."""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any


CHECKPOINT_VERSION = 1


def save_checkpoint(
    run_dir: str | Path,
    method: str,
    state: dict[str, Any],
) -> Path:
    """Atomically save a checkpoint to run_dir/checkpoint.json.

    Writes to a temp file first, then renames for crash safety.
    """
    run_dir = Path(run_dir)
    checkpoint = {
        "_version": CHECKPOINT_VERSION,
        "_method": method,
        "_timestamp": datetime.now().isoformat(),
        **state,
    }
    tmp = run_dir / "checkpoint.json.tmp"
    target = run_dir / "checkpoint.json"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(checkpoint, f, indent=2, ensure_ascii=False)
    tmp.rename(target)
    return target


def load_checkpoint(run_dir: str | Path) -> dict[str, Any] | None:
    """Load checkpoint.json from run_dir. Returns None if not found."""
    path = Path(run_dir) / "checkpoint.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


_TIMESTAMP_RE = re.compile(r"^\d{8}_\d{6}")


def find_latest_run(method_dir: str | Path) -> Path | None:
    """Find the latest YYYYMMDD_HHMMSS* subdirectory under method_dir.

    Matches directories starting with a timestamp (e.g. 20260218_143022,
    20260218_143022_n500).
    """
    method_dir = Path(method_dir)
    if not method_dir.is_dir():
        return None
    timestamp_dirs = sorted(
        [d for d in method_dir.iterdir() if d.is_dir() and _TIMESTAMP_RE.match(d.name)],
        key=lambda d: d.name,
        reverse=True,
    )
    return timestamp_dirs[0] if timestamp_dirs else None
