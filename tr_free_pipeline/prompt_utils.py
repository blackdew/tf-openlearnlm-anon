"""Utility functions for managing evolved tutor prompts."""

import re
from pathlib import Path

_TIMESTAMP_RE = re.compile(r"^\d{8}_\d{6}")


def find_latest_prompt(run_dir: str | Path) -> Path | None:
    """Find the latest evolved tutor prompt in a run directory.

    Searches timestamp subdirectories (YYYYMMDD_HHMMSS/) newest-first,
    then falls back to flat structure for backwards compatibility.

    Returns:
        Path to the latest prompt file, or None if no prompt found.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return None

    # 1. Search timestamp subdirectories (newest first)
    timestamp_dirs = sorted(
        [d for d in run_dir.iterdir() if d.is_dir() and _TIMESTAMP_RE.match(d.name)],
        key=lambda d: d.name,
        reverse=True,
    )
    for ts_dir in timestamp_dirs:
        prompts = sorted(ts_dir.glob("best_tutor_prompt_*.txt"), reverse=True)
        if prompts:
            return prompts[0]

    # 2. Flat structure fallback (timestamped files directly in run_dir)
    timestamped = sorted(run_dir.glob("best_tutor_prompt_*.txt"), reverse=True)
    if timestamped:
        return timestamped[0]

    # 3. Legacy fallback (no timestamp)
    legacy = run_dir / "best_tutor_prompt.txt"
    if legacy.exists():
        return legacy

    return None
