#!/usr/bin/env python3
"""
Aggregate OOD Benchmark Evaluation Results.

Collects all results.json files from benchmark_eval runs and produces:
- Per-method × per-benchmark summary table (CSV)
- Group comparisons (Published vs Proposed vs Insight vs NextGen2)
- Summary JSON

Usage:
    python3 scripts/aggregate_benchmark_results.py
    python3 scripts/aggregate_benchmark_results.py --results_dir runs/benchmark_eval --output_dir runs/benchmark_eval/summary
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


# Method group definitions
METHOD_GROUPS = {
    "baseline": ["baseline"],
    "published": [
        "ace_nothink",
        "evoprompt_nothink",
        "gepa_nothink",
        "miprov2_nothink",
        "opro_nothink",
        "textgrad_nothink",
        "tf_grpo_nothink",
    ],
    "proposed": [
        "adversarial_nothink",
        "condbridge_nothink",
        "curriculumopt_nothink",
        "disco_nothink",
        "dualloop_nothink",
        "frame_nothink",
        "hintchain_nothink",
        "hintgrad_nothink",
        "leakshield_nothink",
        "metablend_nothink",
        "paretograd_nothink",
        "popgrad_nothink",
        "sokrat_nothink",
    ],
    "insight": [
        "contrastopt_nothink",
        "decompreward_nothink",
        "promptdistill_nothink",
        "thinkguard_nothink",
    ],
    "nextgen2": [
        "anchorboost_nothink",
        "principlehint_nothink",
    ],
}

BENCHMARKS = [
    "openlearnlm_skills",
    "openlearnlm_content_knowledge",
    "openlearnlm_pedagogical_knowledge",
    "openlearnlm_attitude",
    "mathtutorbench_scaffolding",
    "mathtutorbench_pedagogy",
]


def get_group(method: str) -> str:
    """Get the group name for a method."""
    for group, members in METHOD_GROUPS.items():
        if method in members:
            return group
    # Auto-detect group from method name for think variants
    if method.startswith("baseline"):
        return "baseline"
    # Check base method (strip think variant suffixes)
    base = method
    for suffix in ("_think_noreward", "_think_reward",
                   "_pedagogical_think_noreward", "_pedagogical_think_reward"):
        if method.endswith(suffix):
            base = method[: -len(suffix)] + "_nothink"
            break
    for group, members in METHOD_GROUPS.items():
        if base in members:
            return group
    return "unknown"


def collect_results(results_dir: Path) -> dict:
    """Collect all results from the benchmark eval directory.

    Returns:
        Dict mapping (method, benchmark_key) -> metrics dict
    """
    results = {}

    for method_dir in sorted(results_dir.iterdir()):
        if not method_dir.is_dir() or method_dir.name == "summary":
            continue
        method = method_dir.name

        for bench_dir in sorted(method_dir.iterdir()):
            if not bench_dir.is_dir():
                continue
            results_file = bench_dir / "results.json"
            if not results_file.exists():
                continue

            with open(results_file) as f:
                data = json.load(f)

            benchmark_key = bench_dir.name  # e.g. "openlearnlm_skills"
            metrics = data.get("metrics", {})
            results[(method, benchmark_key)] = metrics

    return results


def build_summary_table(results: dict) -> list[dict]:
    """Build a flat table of method × benchmark results."""
    rows = []
    methods = sorted(set(m for m, _ in results.keys()))

    for method in methods:
        row = {
            "method": method,
            "group": get_group(method),
        }
        scores = []
        for bench in BENCHMARKS:
            metrics = results.get((method, bench), {})
            mean_score = metrics.get("mean_score")
            accuracy = metrics.get("accuracy")

            if mean_score is not None:
                row[f"{bench}_score"] = mean_score
                scores.append(mean_score)
            else:
                row[f"{bench}_score"] = None

            if accuracy is not None:
                row[f"{bench}_accuracy"] = accuracy

        # Overall average across available benchmarks
        if scores:
            row["avg_score"] = round(sum(scores) / len(scores), 4)
        else:
            row["avg_score"] = None

        rows.append(row)

    return rows


def build_group_summary(rows: list[dict]) -> list[dict]:
    """Aggregate results by method group."""
    group_scores = defaultdict(lambda: defaultdict(list))

    for row in rows:
        group = row["group"]
        for bench in BENCHMARKS:
            score = row.get(f"{bench}_score")
            if score is not None:
                group_scores[group][bench].append(score)
        if row.get("avg_score") is not None:
            group_scores[group]["avg_score"].append(row["avg_score"])

    group_rows = []
    for group in ["baseline", "published", "proposed", "insight", "nextgen2"]:
        if group not in group_scores:
            continue
        grow = {"group": group, "n_methods": len(group_scores[group].get("avg_score", []))}
        for key, vals in group_scores[group].items():
            grow[f"{key}_mean"] = round(sum(vals) / len(vals), 4) if vals else None
            if len(vals) > 1:
                mean = sum(vals) / len(vals)
                variance = sum((v - mean) ** 2 for v in vals) / len(vals)
                grow[f"{key}_std"] = round(variance ** 0.5, 4)
        group_rows.append(grow)

    return group_rows


def save_csv(rows: list[dict], path: Path):
    """Save list of dicts as CSV."""
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    # Ensure consistent columns across all rows
    for row in rows:
        for k in row:
            if k not in fieldnames:
                fieldnames.append(k)

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate OOD Benchmark Evaluation Results"
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="runs/benchmark_eval",
        help="Directory containing benchmark eval results",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (default: results_dir/summary)",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir / "summary"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not results_dir.exists():
        print(f"Error: {results_dir} does not exist")
        sys.exit(1)

    # Collect
    print(f"Collecting results from: {results_dir}")
    results = collect_results(results_dir)
    print(f"Found {len(results)} method × benchmark results")

    if not results:
        print("No results found. Run benchmark evaluations first.")
        sys.exit(1)

    # Build tables
    method_table = build_summary_table(results)
    group_table = build_group_summary(method_table)

    # Print summary
    print()
    print("=" * 80)
    print("Method Results (avg_score)")
    print("=" * 80)
    for row in sorted(method_table, key=lambda r: r.get("avg_score") or 0, reverse=True):
        avg = row.get("avg_score")
        avg_str = f"{avg:.2f}" if avg is not None else "N/A"
        print(f"  {row['method']:30s}  [{row['group']:10s}]  avg={avg_str}")

    print()
    print("=" * 80)
    print("Group Summary")
    print("=" * 80)
    for grow in group_table:
        avg = grow.get("avg_score_mean")
        std = grow.get("avg_score_std", 0)
        avg_str = f"{avg:.2f}" if avg is not None else "N/A"
        std_str = f" ± {std:.2f}" if std else ""
        print(f"  {grow['group']:12s}  (n={grow['n_methods']})  avg={avg_str}{std_str}")

    # Print per-benchmark breakdown
    print()
    print("=" * 80)
    print("Per-Benchmark Group Means")
    print("=" * 80)
    for bench in BENCHMARKS:
        print(f"\n  {bench}:")
        for grow in group_table:
            val = grow.get(f"{bench}_mean")
            if val is not None:
                print(f"    {grow['group']:12s}: {val:.2f}")

    # Save outputs
    save_csv(method_table, output_dir / "method_results.csv")
    save_csv(group_table, output_dir / "group_results.csv")

    summary = {
        "n_methods": len(method_table),
        "n_results": len(results),
        "benchmarks": BENCHMARKS,
        "method_results": method_table,
        "group_results": group_table,
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nSaved to: {output_dir}/")
    print(f"  - method_results.csv")
    print(f"  - group_results.csv")
    print(f"  - summary.json")


if __name__ == "__main__":
    main()
