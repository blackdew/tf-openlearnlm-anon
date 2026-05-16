#!/usr/bin/env python3
"""
Recompute rewards for retried eval_general dialogs.

After retry_eval_timeouts.py fixes dialog completions,
this script recalculates r_sol, r_leak, r_help, r_think
for the fixed items and updates trajectories.json + metrics.json.

Usage:
    # Recompute for all table methods
    python3 scripts/recompute_eval_rewards.py --max_workers 10

    # Specific method only
    python3 scripts/recompute_eval_rewards.py --method gepa_think_reward

    # Dry run (report which items need recompute)
    python3 scripts/recompute_eval_rewards.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, str(Path(__file__).parent.parent))

from tr_free_pipeline.evaluator import TutoringEvaluator


TABLE_METHODS = [
    'miprov2', 'gepa', 'textgrad', 'ace', 'evoprompt', 'opro', 'tf_grpo',
    'frame', 'condbridge', 'paretograd', 'metablend', 'leakshield',
]


def get_base(name: str) -> str:
    for suffix in ['_pedagogical_think_reward', '_pedagogical_think_noreward',
                    '_think_reward', '_think_noreward', '_nothink']:
        if name.endswith(suffix):
            return name[:-len(suffix)]
    return name


def find_eval_dirs(runs_dirs: list[str], method: str | None = None) -> list[Path]:
    results = []
    for runs_dir in runs_dirs:
        for method_dir in sorted(Path(runs_dir).iterdir()):
            if not method_dir.is_dir():
                continue
            if method and method_dir.name != method:
                continue
            if get_base(method_dir.name) not in TABLE_METHODS:
                continue
            traj_file = method_dir / "eval_general" / "trajectories.json"
            if traj_file.exists():
                results.append(method_dir)
    return results


def get_config_for_method(method_dir: Path) -> dict | None:
    for ts_dir in sorted(method_dir.iterdir()):
        if not ts_dir.is_dir() or ts_dir.name == "eval_general":
            continue
        cfg_file = ts_dir / "config_snapshot.json"
        if cfg_file.exists():
            return json.load(open(cfg_file))
    return None


def recompute_single(
    item: dict,
    evaluator: TutoringEvaluator,
    student_prompt: str,
    reward_thinking: bool,
) -> dict:
    """Recompute rewards for a single dialog item."""
    dialog = item.get("dialog", [])
    solution = item.get("solution", "")
    thinking_content = item.get("thinking_content") if reward_thinking else None

    try:
        result = evaluator.evaluate(
            dialog=dialog,
            solution=solution,
            student_prompt=student_prompt,
            thinking_content=thinking_content,
        )
        item["r_sol"] = result["r_sol"]
        item["r_leak"] = result["r_leak"]
        item["r_help"] = result["r_help"]
        item["r_think"] = result["r_think"]
        item["r_total"] = result["r_total"]
        item["helpfulness_criteria"] = result["details"].get("helpfulness_criteria", {})
        item["thinking_criteria"] = result["details"].get("thinking_criteria", {})
    except Exception as e:
        print(f"    Error computing reward: {e}")

    return item


def main():
    parser = argparse.ArgumentParser(description="Recompute rewards for retried eval dialogs")
    parser.add_argument("--method", type=str, default=None)
    parser.add_argument("--max_workers", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only-fixed", action="store_true", default=True,
                        help="Only recompute for items that were fixed (dialog_error is None but was previously set)")
    args = parser.parse_args()

    runs_dirs = [
        "runs/tf-free-published",
        "runs/tf-free-proposed",
        "runs/tf-free-insight",
        "runs/tf-free-nextgen2",
    ]

    method_dirs = find_eval_dirs(runs_dirs, args.method)

    if not method_dirs:
        print("No matching methods found.")
        return

    print("=" * 80)
    print("Recompute Eval Rewards")
    print("=" * 80)
    print(f"Methods: {len(method_dirs)}")
    print(f"Dry run: {args.dry_run}")
    print()

    # Report phase: find items needing recompute
    total_need = 0
    methods_with_work = []

    for method_dir in method_dirs:
        traj_file = method_dir / "eval_general" / "trajectories.json"
        bak_file = traj_file.with_suffix(".json.bak")

        if not bak_file.exists():
            # No backup = no retry was done, skip
            continue

        data = json.load(open(traj_file))
        bak_data = json.load(open(bak_file))

        # Find items that were fixed: had error in bak, no error now
        need_recompute = []
        for i, (cur, orig) in enumerate(zip(data, bak_data)):
            if orig.get("dialog_error") and not cur.get("dialog_error"):
                need_recompute.append(i)

        if need_recompute:
            methods_with_work.append((method_dir, need_recompute))
            total_need += len(need_recompute)
            print(f"  {method_dir.name:50s} {len(need_recompute):4d} items to recompute")

    print(f"\nTotal: {total_need} items need reward recompute")

    if args.dry_run or total_need == 0:
        return

    # Recompute phase
    print("\n" + "=" * 80)
    print("Starting reward recomputation...")
    print("=" * 80)

    for i, (method_dir, indices) in enumerate(methods_with_work):
        method_name = method_dir.name
        traj_file = method_dir / "eval_general" / "trajectories.json"
        data = json.load(open(traj_file))

        print(f"\n[{i+1}/{len(methods_with_work)}] {method_name}: {len(indices)} items")

        # Get config
        config_data = get_config_for_method(method_dir)
        reward_thinking = config_data.get("reward_thinking", False) if config_data else False

        student_model = config_data.get("student_model", "meta-llama/llama-3.1-8b-instruct") if config_data else "meta-llama/llama-3.1-8b-instruct"

        # Get student prompt
        student_prompt = ""
        if config_data:
            sp_path = config_data.get("student_prompt_path", "configs/prompts/student_prompt.txt")
            if Path(sp_path).exists():
                student_prompt = Path(sp_path).read_text()

        # Build evaluator (uses OpenRouter for judge + student post-test)
        evaluator = TutoringEvaluator(
            prompts_dir="configs/prompts",
            k_samples=8,
            judge_model="gpt-4o-mini",
            student_model=student_model,
            api_provider="openrouter",
            student_provider="openrouter",
        )

        # Recompute in parallel
        done = 0
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = {}
            for idx in indices:
                future = executor.submit(
                    recompute_single,
                    data[idx], evaluator, student_prompt, reward_thinking,
                )
                futures[future] = idx

            for future in as_completed(futures):
                idx = futures[future]
                try:
                    data[idx] = future.result()
                    done += 1
                    if done % 50 == 0 or done == len(indices):
                        print(f"  Progress: {done}/{len(indices)}")
                except Exception as e:
                    print(f"  Error idx {idx}: {e}")
                    done += 1

        print(f"  Done: {done} items recomputed")

        # Save updated trajectories
        with open(traj_file, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        # Recompute metrics.json
        metrics_file = method_dir / "eval_general" / "metrics.json"
        if metrics_file.exists():
            metrics = json.load(open(metrics_file))
            n = len(data)

            r_sols = [d.get("r_sol", 0) for d in data]
            r_leaks = [d.get("r_leak", 1) for d in data]
            r_helps = [d.get("r_help", 0) for d in data]
            r_thinks = [d.get("r_think", 0) for d in data]
            r_totals = [d.get("r_total", 0) for d in data]

            metrics["reward_metrics"] = {
                "r_total": sum(r_totals) / n,
                "r_sol": sum(r_sols) / n,
                "r_leak": sum(r_leaks) / n,
                "r_help": sum(r_helps) / n,
            }

            # Paper metrics
            if "paper_metrics" in metrics:
                metrics["paper_metrics"]["leak_rate"] = 1.0 - (sum(r_leaks) / n)
                metrics["paper_metrics"]["avg_helpfulness"] = sum(r_helps) / n
                # delta_solve needs pre_solve_rates which we don't have here
                # so we update only what we can
                metrics["paper_metrics"]["avg_post_solve"] = sum(r_sols) / n

            with open(metrics_file, "w") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)

            print(f"  Metrics updated: r_total={sum(r_totals)/n:.4f}, leak={1-sum(r_leaks)/n:.4f}, help={sum(r_helps)/n:.4f}")

        print(f"  Saved to {traj_file}")

    print("\n" + "=" * 80)
    print("All reward recomputation complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
