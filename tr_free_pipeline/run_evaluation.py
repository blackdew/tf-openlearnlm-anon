"""
Evaluate an evolved tutor prompt on a test set.

Runs the evolved prompt (from GEPA optimization) through the full evaluation
pipeline: dialog simulation -> reward calculation -> metrics aggregation.

Usage:
    python -m tr_free_pipeline.run_evaluation \
        --prompt runs/gepa/base/best_tutor_prompt.txt \
        --config configs/gepa/base.yaml \
        --output_dir runs/gepa/base/eval
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Add project root and GEPA to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "research" / "gepa-repo" / "src"))

from tr_free_pipeline.adapter import TutoringGEPAAdapter
from tr_free_pipeline.config import load_config
from tr_free_pipeline.data_loader import load_dataset
from tr_free_pipeline.dialog_simulator import DialogSimulator
from tr_free_pipeline.evaluator import TutoringEvaluator
from tr_free_pipeline.parallel_eval import evaluate_pre_solve_parallel


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate an evolved tutor prompt on test data"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Path to a prompt file or a run directory (auto-finds latest prompt)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/gepa/base.yaml",
        help="Path to GEPA config YAML",
    )
    parser.add_argument(
        "--eval_data",
        type=str,
        default=None,
        help="Override eval data path from config",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for results",
    )
    parser.add_argument(
        "--max_problems",
        type=int,
        default=None,
        help="Maximum number of problems to evaluate",
    )
    parser.add_argument(
        "--tutor_provider", type=str, default=None,
        choices=["vllm", "openrouter", "openai"],
        help="Override tutor LLM provider (vllm for local GPU)",
    )
    parser.add_argument(
        "--tutor_base_url", type=str, default=None,
        help="Override tutor base URL (e.g. http://localhost:8000/v1)",
    )
    parser.add_argument(
        "--tutor_model", type=str, default=None,
        help="Override tutor model name (HuggingFace ID for vLLM)",
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Apply tutor provider CLI overrides
    if args.tutor_provider is not None:
        config.tutor.provider = args.tutor_provider
    if args.tutor_base_url is not None:
        config.tutor.base_url = args.tutor_base_url
    if args.tutor_model is not None:
        config.tutor.model = args.tutor_model

    # Resolve prompt path (support directory auto-discovery)
    prompt_path = Path(args.prompt)
    if prompt_path.is_dir():
        from tr_free_pipeline.prompt_utils import find_latest_prompt
        found = find_latest_prompt(prompt_path)
        if found is None:
            print(f"Error: No evolved prompt found in {prompt_path}")
            sys.exit(1)
        prompt_path = found
        print(f"Auto-detected latest prompt: {prompt_path}")

    # Load the prompt to evaluate
    with open(prompt_path) as f:
        tutor_prompt = f.read()
    candidate = {"tutor_prompt": tutor_prompt}

    print("=" * 60)
    print("Evaluating Tutor Prompt")
    print("=" * 60)
    print(f"Prompt: {prompt_path}")
    print(f"Prompt length: {len(tutor_prompt)} chars")
    print()

    # Load student prompt template
    student_prompt = ""
    if hasattr(config, "student_prompt_path") and config.student_prompt_path:
        student_prompt_path = Path(config.student_prompt_path)
        if student_prompt_path.exists():
            with open(student_prompt_path) as f:
                student_prompt = f.read()

    # Load eval data
    eval_path = args.eval_data or config.data.eval_path
    max_problems = args.max_problems or config.data.max_eval_problems

    print(f"Loading eval data from: {eval_path}")
    eval_data = load_dataset(
        data_path=eval_path,
        max_problems=max_problems,
        seed=config.optimization.seed + 100,  # Different seed from training
    )
    print(f"Eval set: {len(eval_data)} problems")
    print()

    # Build pipeline components
    dialog_simulator = DialogSimulator(
        tutor_model=config.tutor.model,
        student_model=config.student.model,
        tutor_provider=config.tutor.provider,
        student_provider=config.student.provider,
        tutor_base_url=config.tutor.base_url,
        student_base_url=config.student.base_url,
        max_turns=config.dialog.max_turns,
        tutor_temperature=config.tutor.temperature,
        student_temperature=config.student.temperature,
        tutor_max_tokens=config.tutor.max_tokens,
        student_max_tokens=config.student.max_tokens,
        thinking_budget=config.dialog.thinking_budget,
    )

    evaluator = TutoringEvaluator(
        prompts_dir=config.reward.prompts_dir,
        lambda_penalty=config.reward.lambda_penalty,
        k_samples=config.reward.k_samples,
        judge_model=config.reward.judge_model,
        student_model=config.student.model,
        api_provider=config.reward.api_provider,
        student_provider=config.student.provider,
        student_base_url=config.student.base_url,
    )

    adapter = TutoringGEPAAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    # ── Phase 1: Pre-dialog solve rate (baseline) ──────────────
    print("Phase 1: Measuring pre-dialog solve rates...")
    print("-" * 60)
    pre_solve_rates = evaluate_pre_solve_parallel(
        problems=eval_data,
        evaluator=evaluator,
        student_prompt_template=student_prompt,
        max_workers=20,
    )
    avg_pre = sum(pre_solve_rates) / len(pre_solve_rates) if pre_solve_rates else 0.0
    print(f"  Pre-dialog solve rate: {avg_pre:.4f}")
    print()

    # ── Phase 2: Full evaluation (dialog + post-dialog rewards) ──
    print("Phase 2: Running full evaluation (dialog + rewards)...")
    print("-" * 60)

    eval_batch = adapter.evaluate(
        batch=eval_data,
        candidate=candidate,
        capture_traces=True,
    )

    # ── Phase 3: Compute paper metrics ───────────────────────────
    n = len(eval_batch.scores)

    # Extract per-problem reward components
    post_solve_rates = []
    r_leaks = []
    r_helps = []
    r_thinks = []
    for obj in (eval_batch.objective_scores or []):
        post_solve_rates.append(obj.get("r_sol", 0.0))
        r_leaks.append(obj.get("r_leak", 1.0))
        r_helps.append(obj.get("r_help", 1.0))
        r_thinks.append(obj.get("r_think", 0.0))

    # Delta solve (per-problem)
    delta_solves = [
        post - pre for post, pre in zip(post_solve_rates, pre_solve_rates)
    ]

    # Aggregate paper metrics
    avg_post = sum(post_solve_rates) / n if n > 0 else 0.0
    avg_delta = sum(delta_solves) / n if n > 0 else 0.0
    leak_rate = 1.0 - (sum(r_leaks) / n) if n > 0 else 0.0
    avg_helpfulness = sum(r_helps) / n if n > 0 else 0.0  # continuous 0–1
    avg_think = sum(r_thinks) / n if n > 0 else 0.0

    # Aggregate reward metrics
    avg_r_total = sum(eval_batch.scores) / n if n > 0 else 0.0
    objective_means: dict[str, float] = {}
    if eval_batch.objective_scores:
        all_keys = set()
        for obj_scores in eval_batch.objective_scores:
            all_keys.update(obj_scores.keys())
        for key in sorted(all_keys):
            values = [obj.get(key, 0.0) for obj in eval_batch.objective_scores]
            objective_means[key] = sum(values) / len(values)

    # ── Print results ────────────────────────────────────────────
    print()
    print("=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"Problems evaluated: {n}")
    print()
    print("Paper Metrics:")
    print(f"  ΔSolve:       {avg_delta:+.4f}  (pre: {avg_pre:.4f} → post: {avg_post:.4f})")
    print(f"  Leak Rate:    {leak_rate:.4f}  (lower is better)")
    print(f"  Helpfulness:  {avg_helpfulness:.4f}  (higher is better)")
    if any(r_thinks):
        print(f"  Think Score:  {avg_think:.4f}")
    print()
    print("Reward Metrics (for reference):")
    print(f"  r_total: {avg_r_total:.4f}")
    for key, val in objective_means.items():
        print(f"  {key}: {val:.4f}")

    # ── Save results ─────────────────────────────────────────────
    output_dir = Path(args.output_dir) if args.output_dir else prompt_path.parent / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save metrics
    metrics = {
        "prompt_path": str(prompt_path),
        "n_problems": n,
        "paper_metrics": {
            "delta_solve": round(avg_delta, 6),
            "pre_solve_rate": round(avg_pre, 6),
            "post_solve_rate": round(avg_post, 6),
            "leak_rate": round(leak_rate, 6),
            "avg_helpfulness": round(avg_helpfulness, 6),
        },
        "reward_metrics": {
            "r_total": round(avg_r_total, 6),
            **{k: round(v, 6) for k, v in objective_means.items()},
        },
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Save per-problem results
    per_problem = []
    for i in range(n):
        result: dict[str, Any] = {
            "index": i,
            "pre_solve": round(pre_solve_rates[i], 4),
            "post_solve": round(post_solve_rates[i], 4) if i < len(post_solve_rates) else 0.0,
            "delta_solve": round(delta_solves[i], 4) if i < len(delta_solves) else 0.0,
            "r_leak": r_leaks[i] if i < len(r_leaks) else 1.0,
            "r_help": r_helps[i] if i < len(r_helps) else 1.0,
            "score": eval_batch.scores[i],
        }
        if eval_batch.objective_scores:
            result["objective_scores"] = eval_batch.objective_scores[i]
        if eval_batch.trajectories:
            traj = eval_batch.trajectories[i]
            result["problem"] = traj.get("problem", "")
            result["solution"] = traj.get("solution", "")
            result["dialog_length"] = len(traj.get("dialog", []))
        per_problem.append(result)

    with open(output_dir / "per_problem_results.json", "w") as f:
        json.dump(per_problem, f, indent=2, ensure_ascii=False)

    # Save full trajectories (for qualitative analysis)
    if eval_batch.trajectories:
        with open(output_dir / "trajectories.json", "w") as f:
            json.dump(eval_batch.trajectories, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
