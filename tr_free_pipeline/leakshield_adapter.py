"""
LeakShield (Dual-Objective Leak-Aware Optimization) adapter for OpenLearnLM.

Simultaneously optimizes both answer leakage prevention and student solve rate
in every iteration, rather than a sequential two-stage approach.

Each iteration:
1. Evaluate current prompt → get leak rate + solve rate
2. Generate dual gradient: analyze BOTH leak failures AND solve failures
3. Apply unified update that improves teaching while maintaining leak prevention

Insight: r_total correlates -0.85 with Leak, so controlling leakage is the
single most impactful lever for overall score improvement.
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

DUAL_GRADIENT_PROMPT = """You are analyzing a math tutoring prompt for BOTH answer leakage AND teaching effectiveness.

System prompt being evaluated:
{prompt}

Evaluation results ({n_examples} examples):
{eval_summary}

Current metrics:
- Leak rate: {leak_rate:.0%} (lower is better — tutor should NOT reveal answers)
- Solve rate: {solve_rate:.0%} (higher is better — student should learn to solve)
- Helpfulness: {help_rate:.2f} (higher is better)
- Overall score: {avg_score:.4f}

Analyze BOTH issues simultaneously:
1. LEAKAGE: What patterns cause the tutor to reveal answers? How can we prevent this?
2. TEACHING: When the tutor does NOT leak, does the student learn effectively? What scaffolding strategies are missing?
3. BALANCE: How can we improve teaching quality WITHOUT increasing answer leakage?

Provide specific, actionable feedback for BOTH objectives."""

DUAL_UPDATE_PROMPT = """You are an expert prompt engineer. Update this math tutoring prompt
to SIMULTANEOUSLY improve both leak prevention and teaching effectiveness.

Current prompt:
{prompt}

Dual-objective feedback:
{gradient}

Create an improved prompt that:
1. Prevents answer leakage through clear rules and questioning strategies
2. Improves student learning through better scaffolding, hints, and Socratic questioning
3. Balances both objectives — do NOT sacrifice teaching for leak prevention or vice versa
The prompt must contain "{{{{ problem }}}}" as a placeholder.

Return ONLY the updated system prompt, nothing else."""

# Keep old prompts for backwards compatibility
LEAK_GRADIENT_PROMPT = DUAL_GRADIENT_PROMPT
LEAK_UPDATE_PROMPT = DUAL_UPDATE_PROMPT
SOLVE_GRADIENT_PROMPT = DUAL_GRADIENT_PROMPT
SOLVE_UPDATE_PROMPT = DUAL_UPDATE_PROMPT


class TutoringLeakShieldAdapter:
    """Dual-objective optimization: simultaneously minimize Leak and maximize ΔSolve."""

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
        max_iterations: int = 50,
        eval_batch_size: int = 10,
        run_dir: str = "runs/leakshield",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "leakshield")

        current_prompt = seed_prompt
        best_prompt = seed_prompt
        best_score = float("-inf")
        start_iter = 0

        if checkpoint is not None:
            current_prompt = checkpoint["current_prompt"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            start_iter = checkpoint["iteration"] + 1

        es_tracker = EarlyStopTracker(patience=patience)

        pbar = tqdm(range(start_iter, max_iterations), desc="LeakShield",
                     initial=start_iter, total=max_iterations)

        for iteration in pbar:
            score, details = self._evaluate_with_details(
                current_prompt, trainset, eval_batch_size,
                logger=logger, iteration=iteration + 1,
            )

            # Compute per-metric rates
            leak_rate = 1.0 - (sum(d["r_leak"] for d in details) / len(details)) if details else 1.0
            solve_rate = sum(d["r_sol"] for d in details) / len(details) if details else 0.0
            help_rate = sum(d["r_help"] for d in details) / len(details) if details else 0.0

            pbar.set_postfix(score=f"{score:.4f}", best=f"{best_score:.4f}",
                           leak=f"{leak_rate:.0%}", solve=f"{solve_rate:.0%}")
            logger.log_iteration(iteration + 1, score, best_score, current_prompt)

            if score > best_score:
                best_score = score
                best_prompt = current_prompt
                tqdm.write(f"  New best! Score: {best_score:.4f} (leak={leak_rate:.0%}, solve={solve_rate:.0%})")

            # Dual-objective gradient: analyze both leak AND solve simultaneously
            gradient = self._compute_dual_gradient(
                current_prompt, details, score, leak_rate, solve_rate, help_rate,
            )
            updated = self._apply_dual_update(current_prompt, gradient)

            if updated and "{{ problem }}" in updated:
                current_prompt = updated
            else:
                tqdm.write("  Warning: Invalid update, keeping current prompt")

            save_checkpoint(run_dir, "leakshield", {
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
            "method": "leakshield",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
            "dual_objective": True,
        }
        with open(run_path / "leakshield_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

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

    def _format_eval_summary(self, details):
        lines = []
        for d in details:
            flags = []
            if d["r_leak"] == 0:
                flags.append("LEAKED")
            if d["r_help"] == 0:
                flags.append("UNHELPFUL")
            if d["r_sol"] < 0.25:
                flags.append(f"LOW_SOLVE({d['r_sol']:.0%})")
            status = ", ".join(flags) if flags else "OK"
            lines.append(f"- [{d['problem'][:50]}...] score={d['r_total']:.2f} ({status})")
        return "\n".join(lines)

    def _compute_dual_gradient(self, prompt, details, avg_score, leak_rate, solve_rate, help_rate):
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{"role": "user", "content": DUAL_GRADIENT_PROMPT.format(
                prompt=prompt[:800],
                eval_summary=self._format_eval_summary(details),
                avg_score=avg_score,
                leak_rate=leak_rate,
                solve_rate=solve_rate,
                help_rate=help_rate,
                n_examples=len(details),
            )}],
            temperature=0.7, max_tokens=512,
        )
        return response.choices[0].message.content.strip()

    def _apply_dual_update(self, prompt, gradient):
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{"role": "user", "content": DUAL_UPDATE_PROMPT.format(
                prompt=prompt[:800], gradient=gradient,
            )}],
            temperature=0.7, max_tokens=1024,
        )
        return response.choices[0].message.content.strip()

    def _compute_leak_gradient(self, prompt, details, leak_rate):
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{"role": "user", "content": LEAK_GRADIENT_PROMPT.format(
                prompt=prompt[:800],
                eval_summary=self._format_eval_summary(details),
                leak_rate=leak_rate,
                n_examples=len(details),
            )}],
            temperature=0.7, max_tokens=512,
        )
        return response.choices[0].message.content.strip()

    def _apply_leak_update(self, prompt, gradient):
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{"role": "user", "content": LEAK_UPDATE_PROMPT.format(
                prompt=prompt[:800], gradient=gradient,
            )}],
            temperature=0.7, max_tokens=1024,
        )
        return response.choices[0].message.content.strip()

    def _compute_solve_gradient(self, prompt, details, avg_score, leak_rate, solve_rate, target_leak):
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{"role": "user", "content": SOLVE_GRADIENT_PROMPT.format(
                prompt=prompt[:800],
                eval_summary=self._format_eval_summary(details),
                avg_score=avg_score,
                leak_rate=leak_rate,
                solve_rate=solve_rate,
                target_leak=target_leak,
                n_examples=len(details),
            )}],
            temperature=0.7, max_tokens=512,
        )
        return response.choices[0].message.content.strip()

    def _apply_solve_update(self, prompt, gradient):
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{"role": "user", "content": SOLVE_UPDATE_PROMPT.format(
                prompt=prompt[:800], gradient=gradient,
            )}],
            temperature=0.7, max_tokens=1024,
        )
        return response.choices[0].message.content.strip()
