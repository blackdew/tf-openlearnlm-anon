"""
Parallel batch evaluation utility for all optimization adapters.

Evaluates multiple problems concurrently using ThreadPoolExecutor.
Each problem's dialog + reward evaluation is independent and I/O-bound
(waiting for API responses), making threading effective.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from tr_free_pipeline.dialog_simulator import DialogSimulator
from tr_free_pipeline.evaluator import TutoringEvaluator


def _format_student_prompt(template: str, problem: str) -> str:
    """Format the student prompt template with the problem text."""
    if template:
        return template.replace("{{ problem }}", problem)
    return (
        f"You will act as a student in a conversation with a teacher. "
        f"The conversation is about this math problem: {problem}\n"
        f"Let the teacher guide you. Keep responses brief (1-3 sentences)."
    )


def evaluate_single_problem(
    item: dict[str, Any],
    prompt: str,
    dialog_simulator: DialogSimulator,
    evaluator: TutoringEvaluator,
    student_prompt_template: str,
    enable_thinking: bool = False,
    reward_thinking: bool = False,
    capture_traces: bool = False,
) -> dict[str, Any]:
    """Evaluate a single problem: generate dialog then compute rewards.

    Returns:
        Dict with keys: score, eval_result, dialog_result, problem, solution,
        thinking_content, and optionally trajectory.
    """
    problem = item["problem"]
    solution = item["solution"]
    tutor_prompt = prompt.replace("{{ problem }}", problem)
    student_prompt = _format_student_prompt(student_prompt_template, problem)

    dialog_result = dialog_simulator.generate_dialog(
        problem=problem,
        tutor_system_prompt=tutor_prompt,
        student_system_prompt=student_prompt,
    )

    thinking_content = (
        dialog_result["thinking_content"] if enable_thinking else None
    )
    reward_thinking_content = thinking_content if reward_thinking else None

    eval_result = evaluator.evaluate(
        dialog=dialog_result["dialog"],
        solution=solution,
        student_prompt=student_prompt,
        thinking_content=reward_thinking_content,
    )

    result: dict[str, Any] = {
        "score": eval_result["r_total"],
        "eval_result": eval_result,
        "dialog_result": dialog_result,
        "problem": problem,
        "solution": solution,
        "thinking_content": thinking_content,
        "tutor_prompt": tutor_prompt,
        "student_prompt": student_prompt,
    }

    if capture_traces:
        result["trajectory"] = {
            "problem": problem,
            "solution": solution,
            "dialog": dialog_result["dialog"],
            "thinking_content": thinking_content,
            "tutor_responses": dialog_result.get("tutor_responses", []),
            "r_sol": eval_result["r_sol"],
            "r_leak": eval_result["r_leak"],
            "r_help": eval_result["r_help"],
            "r_think": eval_result["r_think"],
            "r_total": eval_result["r_total"],
            "helpfulness_criteria": eval_result["details"].get(
                "helpfulness_criteria", {}
            ),
            "thinking_criteria": eval_result["details"].get(
                "thinking_criteria", {}
            ),
            "dialog_error": dialog_result.get("error"),
        }

    return result


def evaluate_batch_parallel(
    batch: list[dict[str, Any]],
    prompt: str,
    dialog_simulator: DialogSimulator,
    evaluator: TutoringEvaluator,
    student_prompt_template: str,
    enable_thinking: bool = False,
    reward_thinking: bool = False,
    capture_traces: bool = False,
    max_workers: int = 10,
) -> list[dict[str, Any]]:
    """Evaluate a batch of problems in parallel.

    Each problem's full evaluation (dialog + rewards) runs concurrently.
    Results are returned in the same order as the input batch.

    Args:
        batch: List of problem dicts with "problem" and "solution" keys.
        prompt: Tutor prompt template containing "{{ problem }}".
        dialog_simulator: Dialog simulator instance.
        evaluator: Tutoring evaluator instance.
        student_prompt_template: Student prompt template.
        enable_thinking: Whether thinking mode is enabled.
        reward_thinking: Whether to include thinking in reward.
        capture_traces: Whether to capture detailed trajectories.
        max_workers: Maximum concurrent evaluations.

    Returns:
        List of result dicts (same order as batch), each containing
        score, eval_result, dialog_result, etc.
    """
    if not batch:
        return []

    workers = min(max_workers, len(batch))

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                evaluate_single_problem,
                item=item,
                prompt=prompt,
                dialog_simulator=dialog_simulator,
                evaluator=evaluator,
                student_prompt_template=student_prompt_template,
                enable_thinking=enable_thinking,
                reward_thinking=reward_thinking,
                capture_traces=capture_traces,
            )
            for item in batch
        ]
        # Preserve order
        results = [f.result() for f in futures]

    return results


def evaluate_pre_solve_parallel(
    problems: list[dict[str, Any]],
    evaluator: TutoringEvaluator,
    student_prompt_template: str,
    max_workers: int = 20,
) -> list[float]:
    """Measure pre-dialog solve rates for all problems in parallel.

    Each problem is evaluated independently: the student model tries to solve
    the problem WITHOUT any tutoring dialog (K-sample).

    This is only needed for evaluation (ΔSolve metric), not during optimization.

    Args:
        problems: List of dicts with "problem" and "solution" keys.
        evaluator: TutoringEvaluator (uses internal reward_calculator).
        student_prompt_template: Student prompt template with {{ problem }}.
        max_workers: Maximum concurrent evaluations.

    Returns:
        List of pre-dialog solve rates (float 0.0-1.0), same order as input.
    """
    if not problems:
        return []

    calc = evaluator.reward_calculator

    def _eval_one(item: dict[str, Any]) -> float:
        problem = item["problem"]
        solution = item["solution"]
        student_prompt = _format_student_prompt(student_prompt_template, problem)
        return calc.calculate_pre_solve_rate(problem, solution, student_prompt)

    workers = min(max_workers, len(problems))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_eval_one, item) for item in problems]
        results = [f.result() for f in futures]

    return results
