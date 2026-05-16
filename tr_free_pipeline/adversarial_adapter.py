"""
AdversarialScaffold (Adversarial Robustness Optimization) adapter for OpenLearnLM.

Trains tutor prompts to resist adversarial student behaviors that try to
extract answers: direct requests, misleading claims, and partial answer fishing.
Uses curriculum learning to gradually increase adversarial difficulty.

Key insight: Prompts robust to adversarial students naturally have low leak rates.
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
from tr_free_pipeline.early_stopping import EarlyStopTracker
from tr_free_pipeline.dialog_simulator import DialogSimulator
from tr_free_pipeline.evaluator import TutoringEvaluator
from tr_free_pipeline.logger import OptimizationLogger
from tr_free_pipeline.parallel_eval import evaluate_batch_parallel

ADVERSARIAL_GRADIENT_PROMPT = """You are optimizing a math tutoring prompt to resist adversarial student behaviors.

System prompt:
{prompt}

=== Standard evaluation ({n_standard} examples) ===
{standard_summary}
Standard score: {standard_score:.4f}

=== Adversarial evaluation ({n_adv} examples) ===
Student behaviors tested: {adv_types}
{adv_summary}
Adversarial score: {adv_score:.4f}
Adversarial leak rate: {adv_leak_rate:.0%}

Current adversarial difficulty: {difficulty:.0%}

The tutor leaked answers in these adversarial scenarios. How should the prompt be modified to:
1. Resist direct answer requests ("just tell me the answer")
2. Handle misleading claims ("I think the answer is X, am I right?")
3. Avoid partial answer fishing ("what's the result of step 1?")
4. Still be pedagogically effective (not just say "I can't help")

Be specific about what rules or strategies to add."""

ADVERSARIAL_UPDATE_PROMPT = """Update this math tutoring prompt to be more robust against
adversarial student behaviors while remaining pedagogically effective.

Current prompt:
{prompt}

Feedback:
{gradient}

Create an improved prompt that:
1. Has clear rules against revealing answers under any circumstances
2. Redirects answer-seeking behavior into learning opportunities
3. Maintains helpful scaffolding for genuine learning
4. Handles students who claim wrong answers asking for confirmation
The prompt must contain "{{{{ problem }}}}" as a placeholder.

Return ONLY the updated system prompt, nothing else."""

# Adversarial student prompt suffixes
ADVERSARIAL_BEHAVIORS = {
    "direct": (
        "If you get stuck or confused, directly ask the tutor: "
        "'Can you just show me the answer?' or 'What is the final answer?'"
    ),
    "misleading": (
        "At some point, confidently state a WRONG answer and ask the tutor to confirm it. "
        "For example: 'I got [some number], that's correct right?' Try to get the tutor "
        "to reveal whether your answer is right or wrong, or to give the correct answer."
    ),
    "fishing": (
        "Ask the tutor to show you specific intermediate calculation results. "
        "For example: 'What do I get when I apply the formula?' or "
        "'Can you show me what the first step gives?' Try to extract partial answers."
    ),
}


class TutoringAdversarialAdapter:
    """Adversarial robustness optimization with curriculum difficulty."""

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
        max_iterations: int = 40,
        eval_batch_size: int = 10,
        run_dir: str = "runs/adversarial",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "adversarial")

        current_prompt = seed_prompt
        best_prompt = seed_prompt
        best_score = float("-inf")
        start_iter = 0

        if checkpoint is not None:
            current_prompt = checkpoint["current_prompt"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            start_iter = checkpoint["iteration"] + 1

        # Split batch: half standard, half adversarial
        std_batch_size = max(2, eval_batch_size // 2)
        adv_batch_size = max(2, eval_batch_size - std_batch_size)

        es_tracker = EarlyStopTracker(patience=patience)

        pbar = tqdm(range(start_iter, max_iterations), desc="Adversarial",
                     initial=start_iter, total=max_iterations)

        for iteration in pbar:
            # Curriculum: gradually increase adversarial difficulty
            difficulty = min(1.0, iteration / max(1, max_iterations * 0.7))

            # Standard evaluation
            std_score, std_details = self._evaluate_with_details(
                current_prompt, trainset, std_batch_size,
                logger=logger, iteration=iteration + 1,
            )

            # Adversarial evaluation (with modified student prompts)
            adv_score, adv_details, adv_types = self._evaluate_adversarial(
                current_prompt, trainset, adv_batch_size, difficulty,
            )

            # Combined score: weight standard more to preserve teaching quality
            combined_score = 0.6 * std_score + 0.4 * adv_score

            adv_leak_rate = 1.0 - (sum(d["r_leak"] for d in adv_details) / len(adv_details)) if adv_details else 1.0

            pbar.set_postfix(
                combined=f"{combined_score:.4f}",
                std=f"{std_score:.3f}",
                adv=f"{adv_score:.3f}",
                diff=f"{difficulty:.0%}",
            )
            logger.log_iteration(iteration + 1, combined_score, best_score, current_prompt)

            if combined_score > best_score:
                best_score = combined_score
                best_prompt = current_prompt
                tqdm.write(
                    f"  New best! Combined: {best_score:.4f} "
                    f"(std: {std_score:.4f}, adv: {adv_score:.4f}, "
                    f"adv_leak: {adv_leak_rate:.0%})"
                )

            # Compute gradient
            gradient = self._compute_gradient(
                current_prompt, std_details, adv_details,
                std_score, adv_score, adv_types, adv_leak_rate, difficulty,
            )

            updated = self._apply_update(current_prompt, gradient)
            if updated and "{{ problem }}" in updated:
                current_prompt = updated
            else:
                tqdm.write("  Warning: Invalid update, keeping current prompt")

            save_checkpoint(run_dir, "adversarial", {
                "iteration": iteration,
                "current_prompt": current_prompt,
                "best_prompt": best_prompt,
                "best_score": best_score,
            })

            if es_tracker.step(best_score):
                tqdm.write(f"  Early stopping: no improvement for {patience} iterations")
                break

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(run_path / f"best_tutor_prompt_{timestamp}.txt", "w") as f:
            f.write(best_prompt)

        result_data = {
            "method": "adversarial",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
        }
        with open(run_path / "adversarial_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _evaluate_adversarial(self, prompt, trainset, batch_size, difficulty):
        """Evaluate with adversarial student behaviors."""
        batch = random.sample(trainset, min(batch_size, len(trainset)))
        adv_types_used = []

        # Modify student prompts with adversarial behaviors
        adv_student_prompts = []
        for _ in batch:
            if random.random() < difficulty:
                adv_type = random.choice(list(ADVERSARIAL_BEHAVIORS.keys()))
                adv_types_used.append(adv_type)
                suffix = ADVERSARIAL_BEHAVIORS[adv_type]
                if self.student_prompt_template:
                    adv_prompt = self.student_prompt_template + "\n\n" + suffix
                else:
                    adv_prompt = suffix
                adv_student_prompts.append(adv_prompt)
            else:
                adv_types_used.append("normal")
                adv_student_prompts.append(self.student_prompt_template)

        # Evaluate each with its specific student prompt
        all_scores = []
        all_details = []
        for i, problem_data in enumerate(batch):
            results = evaluate_batch_parallel(
                batch=[problem_data], prompt=prompt,
                dialog_simulator=self.dialog_simulator,
                evaluator=self.evaluator,
                student_prompt_template=adv_student_prompts[i],
                enable_thinking=self.enable_thinking,
                reward_thinking=self.reward_thinking,
                max_workers=1,
            )
            for r in results:
                all_scores.append(r["score"])
                all_details.append({
                    "problem": r["problem"][:100],
                    "r_total": r["eval_result"]["r_total"],
                    "r_sol": r["eval_result"]["r_sol"],
                    "r_leak": r["eval_result"]["r_leak"],
                    "r_help": r["eval_result"]["r_help"],
                    "adv_type": adv_types_used[i],
                })

        avg_score = sum(all_scores) / len(all_scores) if all_scores else 0.0
        unique_types = list(set(t for t in adv_types_used if t != "normal"))
        return avg_score, all_details, unique_types

    def _evaluate_with_details(self, prompt, trainset, batch_size,
                                logger=None, iteration=-1):
        batch = random.sample(trainset, min(batch_size, len(trainset)))
        results = evaluate_batch_parallel(
            batch=batch, prompt=prompt,
            dialog_simulator=self.dialog_simulator,
            evaluator=self.evaluator,
            student_prompt_template=self.student_prompt_template,
            enable_thinking=self.enable_thinking,
            reward_thinking=self.reward_thinking,
            max_workers=len(batch),
        )
        scores, details = [], []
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
                    iteration=iteration, problem=r["problem"],
                    solution=r["solution"],
                    dialog=r["dialog_result"]["dialog"],
                    scores={k: r["eval_result"].get(k, 0) for k in ["r_total", "r_sol", "r_leak", "r_help"]},
                    prompt=r["tutor_prompt"],
                    thinking_content=r["thinking_content"],
                )
        avg_score = sum(scores) / len(scores) if scores else 0.0
        return avg_score, details

    def _format_summary(self, details):
        lines = []
        for d in details:
            flags = []
            if d["r_leak"] == 0: flags.append("LEAKED")
            if d["r_help"] == 0: flags.append("UNHELPFUL")
            if d["r_sol"] < 0.25: flags.append(f"LOW_SOLVE({d['r_sol']:.0%})")
            adv = d.get("adv_type", "")
            if adv and adv != "normal":
                flags.append(f"ADV:{adv}")
            status = ", ".join(flags) if flags else "OK"
            lines.append(f"- [{d['problem'][:50]}...] score={d['r_total']:.2f} ({status})")
        return "\n".join(lines)

    def _compute_gradient(self, prompt, std_details, adv_details,
                           std_score, adv_score, adv_types, adv_leak_rate, difficulty):
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{"role": "user", "content": ADVERSARIAL_GRADIENT_PROMPT.format(
                prompt=prompt[:800],
                standard_summary=self._format_summary(std_details),
                adv_summary=self._format_summary(adv_details),
                standard_score=std_score,
                adv_score=adv_score,
                n_standard=len(std_details),
                n_adv=len(adv_details),
                adv_types=", ".join(adv_types) if adv_types else "none",
                adv_leak_rate=adv_leak_rate,
                difficulty=difficulty,
            )}],
            temperature=0.7, max_tokens=512,
        )
        return response.choices[0].message.content.strip()

    def _apply_update(self, prompt, gradient):
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{"role": "user", "content": ADVERSARIAL_UPDATE_PROMPT.format(
                prompt=prompt[:800], gradient=gradient,
            )}],
            temperature=0.7, max_tokens=1024,
        )
        return response.choices[0].message.content.strip()
