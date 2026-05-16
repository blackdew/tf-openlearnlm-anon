"""
Training-Free GRPO adapter for OpenLearnLM.

Training-Free GRPO optimizes the context (system prompt) instead of model
parameters, using group relative policy optimization in context space.
It generates multiple prompt variants, evaluates them, and uses relative
scoring to guide prompt evolution.

Reference: Cai et al., 2025 (arXiv:2510.08191)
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


VARIANT_GENERATION_PROMPT = """You are optimizing a math tutoring system prompt. Generate a variant
of the current prompt that modifies it in the direction suggested by the feedback.

Current prompt:
{prompt}

Relative feedback (what works vs what doesn't based on group comparison):
{feedback}

Generate a variant that:
- Strengthens aspects that scored above average
- Modifies aspects that scored below average
- Must contain "{{{{ problem }}}}" as a placeholder for the math problem
- Never reveals answers; uses Socratic questioning

Return ONLY the variant prompt, nothing else."""


class TutoringTFGRPOAdapter:
    """Training-Free GRPO adapter for math tutoring prompt optimization.

    Uses group relative scoring to optimize prompts:
    1. Generate a group of prompt variants
    2. Evaluate all variants on the same batch
    3. Compute relative advantages (above/below group mean)
    4. Use advantages to guide next round of variant generation
    """

    def __init__(
        self,
        dialog_simulator: DialogSimulator,
        evaluator: TutoringEvaluator,
        optimizer_model: str = "openai/gpt-4o-mini",
        student_prompt_template: str = "",
        enable_thinking: bool = False,
        reward_thinking: bool = False,
        group_size: int = 4,
    ):
        self.dialog_simulator = dialog_simulator
        self.evaluator = evaluator
        self.optimizer_model = optimizer_model
        self.student_prompt_template = student_prompt_template
        self.enable_thinking = enable_thinking
        self.reward_thinking = reward_thinking
        self.group_size = group_size

    def run_optimization(
        self,
        seed_prompt: str,
        trainset: list[dict[str, Any]],
        valset: list[dict[str, Any]] | None = None,
        max_iterations: int = 30,
        eval_batch_size: int = 10,
        run_dir: str = "runs/tf_grpo",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        """Run Training-Free GRPO optimization loop."""
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "tf_grpo")

        current_prompt = seed_prompt
        best_prompt = seed_prompt
        best_score = -1.0
        start_iter = 0

        if checkpoint is not None:
            # Resume from checkpoint
            current_prompt = checkpoint["current_prompt"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            start_iter = checkpoint["iteration"] + 1
        else:
            # Evaluate seed
            seed_score = self._evaluate_prompt(seed_prompt, trainset, eval_batch_size, logger=logger, iteration=0)
            best_score = seed_score
            logger.log_iteration(0, seed_score, seed_score, seed_prompt)
            tqdm.write(f"Seed score: {seed_score:.4f}")

        es_tracker = EarlyStopTracker(patience=patience)
        pbar = tqdm(range(start_iter, max_iterations), desc="TF-GRPO", initial=start_iter, total=max_iterations)
        for iteration in pbar:

            # Step 1: Generate group of variants
            variants = [current_prompt]
            for _ in range(self.group_size - 1):
                try:
                    variant = self._generate_variant(current_prompt, "")
                    if variant and "{{ problem }}" in variant:
                        variants.append(variant)
                    else:
                        variants.append(current_prompt)
                except Exception:
                    variants.append(current_prompt)

            # Step 2: Evaluate all variants on the same batch
            batch = random.sample(trainset, min(eval_batch_size, len(trainset)))
            group_scores = []
            for v_idx, variant in enumerate(variants):
                score = self._evaluate_on_batch(variant, batch, logger=logger, iteration=iteration + 1)
                group_scores.append(score)

            # Step 3: Compute relative advantages
            group_mean = sum(group_scores) / len(group_scores)
            group_std = max(
                (sum((s - group_mean) ** 2 for s in group_scores) / len(group_scores)) ** 0.5,
                1e-8,
            )
            advantages = [(s - group_mean) / group_std for s in group_scores]

            # Step 4: Select best variant
            best_variant_idx = max(range(len(group_scores)), key=lambda i: group_scores[i])
            best_variant_score = group_scores[best_variant_idx]

            pbar.set_postfix(gmean=f"{group_mean:.4f}", best=f"{best_score:.4f}")

            if best_variant_score > best_score:
                best_score = best_variant_score
                best_prompt = variants[best_variant_idx]
                tqdm.write(f"  New best! Score: {best_score:.4f}")

            # Step 5: Generate feedback from relative advantages
            feedback = self._format_relative_feedback(variants, group_scores, advantages)

            # Step 6: Generate next round's base prompt using advantage-weighted feedback
            current_prompt = self._update_prompt(
                variants[best_variant_idx], feedback
            )
            if not current_prompt or "{{ problem }}" not in current_prompt:
                current_prompt = variants[best_variant_idx]

            logger.log_iteration(
                iteration + 1, best_variant_score, best_score,
                variants[best_variant_idx],
                extra={"group_mean": group_mean, "group_size": len(variants)},
            )

            save_checkpoint(run_dir, "tf_grpo", {
                "iteration": iteration,
                "current_prompt": current_prompt,
                "best_prompt": best_prompt,
                "best_score": best_score,
            })

            if es_tracker.step(best_score):
                tqdm.write(f"  Early stopping: no improvement for {patience} iterations")
                break

        # Save best prompt
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prompt_filename = f"best_tutor_prompt_{timestamp}.txt"
        with open(run_path / prompt_filename, "w") as f:
            f.write(best_prompt)

        result_data = {
            "method": "tf_grpo",
            "iterations": max_iterations,
            "group_size": self.group_size,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
        }
        with open(run_path / "tf_grpo_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _generate_variant(self, prompt: str, feedback: str) -> str:
        """Generate a prompt variant."""
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": VARIANT_GENERATION_PROMPT.format(
                    prompt=prompt[:800],
                    feedback=feedback if feedback else "No feedback yet. Create a diverse variant.",
                ),
            }],
            temperature=1.0,
            max_tokens=1024,
        )
        return response.choices[0].message.content.strip()

    def _update_prompt(self, best_variant: str, feedback: str) -> str:
        """Update the best variant using relative feedback."""
        return self._generate_variant(best_variant, feedback)

    def _format_relative_feedback(
        self,
        variants: list[str],
        scores: list[float],
        advantages: list[float],
    ) -> str:
        """Format relative advantages into natural language feedback."""
        lines = []
        sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        lines.append(f"Group comparison ({len(variants)} variants):")
        lines.append(f"  Mean score: {sum(scores)/len(scores):.4f}")
        lines.append(f"  Best: {max(scores):.4f}, Worst: {min(scores):.4f}")
        lines.append("")

        # Highlight what the best variant does differently
        best_idx = sorted_indices[0]
        worst_idx = sorted_indices[-1]
        lines.append(f"Best variant (advantage: +{advantages[best_idx]:.2f}):")
        lines.append(f"  {variants[best_idx][:200]}...")
        lines.append(f"Worst variant (advantage: {advantages[worst_idx]:.2f}):")
        lines.append(f"  {variants[worst_idx][:200]}...")

        return "\n".join(lines)

    def _evaluate_on_batch(
        self,
        prompt: str,
        batch: list[dict[str, Any]],
        logger: OptimizationLogger | None = None,
        iteration: int = -1,
    ) -> float:
        """Evaluate a prompt on a specific batch."""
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
        for idx, r in enumerate(results):
            scores.append(r["score"])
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

        return sum(scores) / len(scores) if scores else 0.0

    def _evaluate_prompt(
        self,
        prompt: str,
        trainset: list[dict[str, Any]],
        batch_size: int,
        logger: OptimizationLogger | None = None,
        iteration: int = -1,
    ) -> float:
        """Evaluate a prompt on a random batch from trainset."""
        batch = random.sample(trainset, min(batch_size, len(trainset)))
        return self._evaluate_on_batch(prompt, batch, logger=logger, iteration=iteration)

    def _format_student_prompt(self, problem: str) -> str:
        if self.student_prompt_template:
            return self.student_prompt_template.replace("{{ problem }}", problem)
        return (
            f"You will act as a student in a conversation with a teacher. "
            f"The conversation is about this math problem: {problem}\n"
            f"Let the teacher guide you. Keep responses brief (1-3 sentences)."
        )
