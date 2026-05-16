"""
TextGrad adapter for OpenLearnLM.

TextGrad uses LLM-generated "textual gradients" (natural language feedback)
to iteratively improve prompts, analogous to gradient descent.

Reference: Yuksekgonul et al., Stanford, 2024 (arXiv:2406.07496)
    pip install textgrad
"""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import litellm
from tqdm import tqdm

from tr_free_pipeline.checkpoint import save_checkpoint
from tr_free_pipeline.dialog_simulator import DialogSimulator
from tr_free_pipeline.early_stopping import EarlyStopTracker
from tr_free_pipeline.evaluator import TutoringEvaluator
from tr_free_pipeline.logger import OptimizationLogger
from tr_free_pipeline.parallel_eval import evaluate_batch_parallel


GRADIENT_PROMPT = """You are evaluating a math tutoring system prompt. Analyze the tutoring results
and provide specific textual "gradients" — feedback on what to change.

System prompt being evaluated:
{prompt}

Evaluation results from {n_examples} examples:
{eval_summary}

Average score: {avg_score:.4f} (max 1.0)

Provide specific, actionable feedback on how to improve this prompt:
1. What is working well? (preserve these aspects)
2. What is failing? (specific problems with examples)
3. Concrete changes to make (be specific about wording)

Be concise and actionable."""

UPDATE_PROMPT = """You are an expert prompt engineer. Update the math tutoring system prompt
based on the textual gradient (feedback) below.

Current prompt:
{prompt}

Textual gradient (feedback):
{gradient}

Apply the feedback to create an improved prompt.
The prompt must contain "{{{{ problem }}}}" as a placeholder for the math problem.
Preserve aspects that work well. Fix the identified issues.

Return ONLY the updated system prompt, nothing else."""


class TutoringTextGradAdapter:
    """TextGrad adapter for math tutoring prompt optimization.

    Iteratively computes "textual gradients" (natural language feedback)
    and applies them to improve the prompt.
    """

    def __init__(
        self,
        dialog_simulator: DialogSimulator,
        evaluator: TutoringEvaluator,
        optimizer_model: str = "openai/gpt-4o-mini",
        student_prompt_template: str = "",
        enable_thinking: bool = False,
        reward_thinking: bool = False,
    ):
        self.dialog_simulator = dialog_simulator
        self.evaluator = evaluator
        self.optimizer_model = optimizer_model
        self.student_prompt_template = student_prompt_template
        self.enable_thinking = enable_thinking
        self.reward_thinking = reward_thinking

    def run_optimization(
        self,
        seed_prompt: str,
        trainset: list[dict[str, Any]],
        valset: list[dict[str, Any]] | None = None,
        max_iterations: int = 30,
        eval_batch_size: int = 10,
        run_dir: str = "runs/textgrad",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        """Run TextGrad optimization loop."""
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "textgrad")

        current_prompt = seed_prompt
        best_prompt = seed_prompt
        best_score = float("-inf")
        start_iter = 0

        if checkpoint is not None:
            # Resume from checkpoint
            current_prompt = checkpoint["current_prompt"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            start_iter = checkpoint["iteration"] + 1

        es_tracker = EarlyStopTracker(patience=patience)
        pbar = tqdm(range(start_iter, max_iterations), desc="TextGrad", initial=start_iter, total=max_iterations)
        for iteration in pbar:

            # Evaluate current prompt and collect detailed results
            score, eval_details = self._evaluate_with_details(
                current_prompt, trainset, eval_batch_size, logger=logger, iteration=iteration + 1,
            )
            pbar.set_postfix(score=f"{score:.4f}", best=f"{best_score:.4f}")
            logger.log_iteration(iteration + 1, score, best_score, current_prompt)

            if score > best_score:
                best_score = score
                best_prompt = current_prompt
                tqdm.write(f"  New best! Score: {best_score:.4f}")

            # Compute textual gradient
            gradient = self._compute_gradient(current_prompt, eval_details, score)

            # Apply gradient to get updated prompt
            updated = self._apply_gradient(current_prompt, gradient)
            if updated and "{{ problem }}" in updated:
                current_prompt = updated
            else:
                tqdm.write("  Warning: Invalid update, keeping current prompt")

            save_checkpoint(run_dir, "textgrad", {
                "iteration": iteration,
                "current_prompt": current_prompt,
                "best_prompt": best_prompt,
                "best_score": best_score,
            })

            if es_tracker.step(best_score):
                tqdm.write(f"  Early stopping: no improvement for {patience} iterations")
                break

        # Final evaluation
        final_score, _ = self._evaluate_with_details(current_prompt, trainset, eval_batch_size)
        if final_score > best_score:
            best_score = final_score
            best_prompt = current_prompt

        # Save best prompt
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prompt_filename = f"best_tutor_prompt_{timestamp}.txt"
        with open(run_path / prompt_filename, "w") as f:
            f.write(best_prompt)

        result_data = {
            "method": "textgrad",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
        }
        with open(run_path / "textgrad_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _evaluate_with_details(
        self,
        prompt: str,
        trainset: list[dict[str, Any]],
        batch_size: int,
        logger: OptimizationLogger | None = None,
        iteration: int = -1,
    ) -> tuple[float, list[dict[str, Any]]]:
        """Evaluate a prompt and return detailed per-example results."""
        batch = random.sample(trainset, min(batch_size, len(trainset)))
        results = evaluate_batch_parallel(
            batch=batch,
            prompt=prompt,
            dialog_simulator=self.dialog_simulator,
            evaluator=self.evaluator,
            student_prompt_template=self.student_prompt_template,
            enable_thinking=self.enable_thinking,
            reward_thinking=self.reward_thinking,
            max_workers=len(batch),
        )

        scores = []
        details = []
        for idx, r in enumerate(results):
            scores.append(r["score"])
            details.append({
                "problem": r["problem"][:100],
                "r_total": r["eval_result"]["r_total"],
                "r_sol": r["eval_result"]["r_sol"],
                "r_leak": r["eval_result"]["r_leak"],
                "r_help": r["eval_result"]["r_help"],
            })
            if logger and idx == 0:
                logger.log_rollout(
                    iteration=iteration,
                    problem=r["problem"],
                    solution=r["solution"],
                    dialog=r["dialog_result"]["dialog"],
                    scores={
                        "r_total": r["eval_result"]["r_total"],
                        "r_sol": r["eval_result"].get("r_sol", 0),
                        "r_leak": r["eval_result"].get("r_leak", 0),
                        "r_help": r["eval_result"].get("r_help", 0),
                    },
                    prompt=r["tutor_prompt"],
                    thinking_content=r["thinking_content"],
                )

        avg_score = sum(scores) / len(scores) if scores else 0.0
        return avg_score, details

    def _compute_gradient(
        self, prompt: str, details: list[dict[str, Any]], avg_score: float
    ) -> str:
        """Compute textual gradient from evaluation results."""
        # Summarize evaluation results
        summary_lines = []
        for d in details:
            if "error" in d:
                summary_lines.append(f"- [{d['problem'][:50]}...] ERROR: {d['error']}")
            else:
                flags = []
                if d["r_leak"] == 0:
                    flags.append("LEAKED")
                if d["r_help"] == 0:
                    flags.append("UNHELPFUL")
                if d["r_sol"] < 0.25:
                    flags.append(f"LOW_SOLVE({d['r_sol']:.0%})")
                status = ", ".join(flags) if flags else "OK"
                summary_lines.append(
                    f"- [{d['problem'][:50]}...] score={d['r_total']:.2f} ({status})"
                )

        eval_summary = "\n".join(summary_lines)

        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": GRADIENT_PROMPT.format(
                    prompt=prompt[:800],
                    eval_summary=eval_summary,
                    avg_score=avg_score,
                    n_examples=len(details),
                ),
            }],
            temperature=0.7,
            max_tokens=512,
        )
        return response.choices[0].message.content.strip()

    def _apply_gradient(self, prompt: str, gradient: str) -> str:
        """Apply textual gradient to produce updated prompt."""
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": UPDATE_PROMPT.format(
                    prompt=prompt[:800],
                    gradient=gradient,
                ),
            }],
            temperature=0.7,
            max_tokens=1024,
        )
        return response.choices[0].message.content.strip()

    def _format_student_prompt(self, problem: str) -> str:
        if self.student_prompt_template:
            return self.student_prompt_template.replace("{{ problem }}", problem)
        return (
            f"You will act as a student in a conversation with a teacher. "
            f"The conversation is about this math problem: {problem}\n"
            f"Let the teacher guide you. Keep responses brief (1-3 sentences)."
        )
