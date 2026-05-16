#!/usr/bin/env python3
"""Flatten best optimized prompts from runs/ into a submission-friendly tree.

Source layout (any of the four run roots below):
    runs/tf-free-published/{method}_{condition}/<ts>_n100/best_tutor_prompt_<ts>.txt
    runs/tf-free-proposed/{method}_{condition}/<ts>_n100/best_tutor_prompt_<ts>.txt
    runs/tf-free-nextgen2/{method}_{condition}/<ts>_n100/best_tutor_prompt_<ts>.txt
    runs/tf-free-insight/{method}_{condition}/<ts>_n100/best_tutor_prompt_<ts>.txt

Output layout:
    prompts/published/{method}_{condition}.txt   (only tf-free-published source)
    prompts/proposed/{method}_{condition}.txt    (tf-free-{proposed,nextgen2,insight})
    prompts/manifest.json

Only the five canonical conditions are extracted:
    nothink, think_noreward, think_reward,
    pedagogical_think_noreward, pedagogical_think_reward
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

CANONICAL_CONDITIONS = (
    "nothink",
    "think_noreward",
    "think_reward",
    "pedagogical_think_noreward",
    "pedagogical_think_reward",
)

# Each source run root maps to one output bucket.
RUN_ROOTS = {
    "tf-free-published": "published",
    "tf-free-proposed":  "proposed",
    "tf-free-nextgen2":  "proposed",
    "tf-free-insight":   "proposed",
}
ORIGINS = ("published", "proposed")


def parse_method_condition(dir_name: str) -> tuple[str, str] | None:
    """Split '<method>_<condition>' if condition matches the canonical set."""
    for cond in sorted(CANONICAL_CONDITIONS, key=len, reverse=True):
        suffix = "_" + cond
        if dir_name.endswith(suffix):
            method = dir_name[: -len(suffix)]
            if method:
                return method, cond
    return None


def newest_best_prompt(method_cond_dir: Path) -> Path | None:
    candidates = sorted(method_cond_dir.glob("*/best_tutor_prompt_*.txt"))
    return candidates[-1] if candidates else None


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    runs_root = repo_root / "runs"
    out_root = repo_root / "prompts"
    out_root.mkdir(exist_ok=True)

    # Pass 1: classify each run dir, count condition coverage per (origin, method).
    candidates: list[dict] = []
    experimental_skipped: list[str] = []
    coverage: dict[tuple[str, str], set[str]] = {}

    for run_dir_name, origin in RUN_ROOTS.items():
        origin_runs = runs_root / run_dir_name
        if not origin_runs.is_dir():
            continue
        for method_cond_dir in sorted(p for p in origin_runs.iterdir() if p.is_dir()):
            parsed = parse_method_condition(method_cond_dir.name)
            if parsed is None:
                experimental_skipped.append(f"{run_dir_name}/{method_cond_dir.name}")
                continue
            method, condition = parsed
            candidates.append({"origin": origin, "method": method,
                               "condition": condition, "dir": method_cond_dir})
            coverage.setdefault((origin, method), set()).add(condition)

    # Pass 2: extract only methods that cover all 5 canonical conditions.
    full_methods = {key for key, conds in coverage.items()
                    if conds == set(CANONICAL_CONDITIONS)}

    extracted: list[dict] = []
    no_prompt_file: list[str] = []

    for c in candidates:
        key = (c["origin"], c["method"])
        if key not in full_methods:
            experimental_skipped.append(f"{c['origin']}/{c['dir'].name}")
            continue

        src = newest_best_prompt(c["dir"])
        full_key = f"{c['origin']}/{c['method']}_{c['condition']}"
        if src is None:
            no_prompt_file.append(full_key)
            continue

        (out_root / c["origin"]).mkdir(exist_ok=True)
        dst = out_root / c["origin"] / f"{c['method']}_{c['condition']}.txt"
        shutil.copyfile(src, dst)
        extracted.append({
            "origin": c["origin"],
            "method": c["method"],
            "condition": c["condition"],
            "source_relative": str(src.relative_to(repo_root)),
            "output_relative": str(dst.relative_to(repo_root)),
            "size_bytes": dst.stat().st_size,
        })

    extracted_keys = {f"{e['origin']}/{e['method']}_{e['condition']}" for e in extracted}
    expected_keys = {
        f"{origin}/{method}_{cond}"
        for origin, method in full_methods
        for cond in CANONICAL_CONDITIONS
    }
    missing_conditions = sorted(expected_keys - extracted_keys)
    experimental_skipped = sorted(set(experimental_skipped))

    manifest = {
        "canonical_conditions": list(CANONICAL_CONDITIONS),
        "counts": {
            "extracted": len(extracted),
            "experimental_skipped": len(experimental_skipped),
            "missing_canonical_combo": len(missing_conditions),
            "no_prompt_file": len(no_prompt_file),
        },
        "methods": {
            origin: sorted({m for o, m in full_methods if o == origin})
            for origin in ORIGINS
        },
        "extracted": extracted,
        "missing_canonical_combo": missing_conditions,
        "no_prompt_file": no_prompt_file,
        "experimental_skipped": experimental_skipped,
    }

    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"Extracted {len(extracted)} prompts to {out_root.relative_to(repo_root)}/")
    print(f"  experimental dirs skipped: {len(experimental_skipped)}")
    print(f"  missing canonical combos:  {len(missing_conditions)}")
    print(f"  dirs with no prompt file:  {len(no_prompt_file)}")


if __name__ == "__main__":
    main()
