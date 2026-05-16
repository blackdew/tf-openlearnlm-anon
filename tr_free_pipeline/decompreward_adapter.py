"""
DecompReward (Decomposed Reward Micro-Gradient) adapter for OpenLearnLM.

Key insight: Optimizing on r_total alone conflates leak prevention, solve rate,
and helpfulness. DecompReward generates INDEPENDENT micro-gradients for each
reward component and applies them in priority order:
  1. Leak prevention (highest priority — fixes leaks first)
  2. Solve rate improvement
  3. Helpfulness improvement

Difference from LeakShield:
- LeakShield: two sequential stages (anti-leak then general)
- DecompReward: EVERY iteration applies 3 prioritized micro-gradients
  with rollback protection (revert if leak worsens)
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

LEAK_GRADIENT_PROMPT = """You are fixing ANSWER LEAKAGE in a math tutoring prompt.
Focus ONLY on preventing the tutor from revealing answers, solutions, or key steps.

Current prompt:
{prompt}

=== Leak Analysis ({n_examples} examples) ===
Leak rate: {leak_rate:.0%} (examples where answer was revealed)
{leak_details}

Average r_leak score: {avg_leak:.4f} (1.0 = no leak, 0.0 = full leak)

Provide ONLY anti-leak feedback:
1. What specific phrases or structures are causing leaks?
2. What anti-leak rules should be added or strengthened?
3. What response patterns lead to inadvertent answer revelation?

Do NOT address solve rate or helpfulness — only leak prevention."""

SOLVE_GRADIENT_PROMPT = """You are improving SOLVE RATE for a math tutoring prompt.
Focus ONLY on helping students actually solve problems through better guidance.

Current prompt:
{prompt}

=== Solve Analysis ({n_examples} examples) ===
{solve_details}

Average r_sol score: {avg_sol:.4f}

Provide ONLY solve-rate feedback:
1. How can the scaffolding be improved?
2. What hints or guidance patterns help students arrive at the answer?
3. What Socratic techniques could improve student success?

Do NOT address leak prevention or helpfulness — only solve rate."""

HELP_GRADIENT_PROMPT = """You are improving HELPFULNESS for a math tutoring prompt.
Focus ONLY on making the tutoring interaction more helpful and engaging.

Current prompt:
{prompt}

=== Helpfulness Analysis ({n_examples} examples) ===
{help_details}

Average r_help score: {avg_help:.4f}

Provide ONLY helpfulness feedback:
1. How can the tutor be more responsive to student needs?
2. What engagement techniques could improve helpfulness?
3. What pedagogical best practices are missing?

Do NOT address leak prevention or solve rate — only helpfulness."""

DECOMP_UPDATE_PROMPT = """Update this math tutoring prompt based on prioritized feedback.
Apply changes in order of priority (most important first).

Current prompt:
{prompt}

=== Priority 1: Leak Prevention ===
{leak_gradient}

=== Priority 2: Solve Rate ===
{solve_gradient}

=== Priority 3: Helpfulness ===
{help_gradient}

IMPORTANT:
- Leak prevention changes take absolute priority — never compromise anti-leak rules
- Solve rate changes should not weaken anti-leak measures
- Helpfulness changes are lowest priority and should not conflict with above

The prompt must contain "{{{{ problem }}}}" as a placeholder.
Return ONLY the updated system prompt, nothing else."""


class TutoringDecompRewardAdapter:
    """Decomposed reward micro-gradient optimizer with priority ordering."""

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
        run_dir: str = "runs/decompreward",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "decompreward")

        current_prompt = seed_prompt
        best_prompt = seed_prompt
        best_score = float("-inf")
        best_leak_score = float("-inf")
        start_iter = 0

        if checkpoint is not None:
            current_prompt = checkpoint["current_prompt"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            best_leak_score = checkpoint.get("best_leak_score", float("-inf"))
            start_iter = checkpoint["iteration"] + 1

        es_tracker = EarlyStopTracker(patience=patience)
        pbar = tqdm(
            range(start_iter, max_iterations),
            desc="DecompReward",
            initial=start_iter,
            total=max_iterations,
        )

        for iteration in pbar:
            # Evaluate and decompose
            score, details, decomposed = self._evaluate_decomposed(
                current_prompt, trainset, eval_batch_size,
                logger=logger, iteration=iteration + 1,
            )

            pbar.set_postfix(
                score=f"{score:.4f}",
                leak=f"{decomposed['avg_leak']:.2f}",
                sol=f"{decomposed['avg_sol']:.2f}",
                help=f"{decomposed['avg_help']:.2f}",
                best=f"{best_score:.4f}",
            )
            logger.log_iteration(iteration + 1, score, best_score, current_prompt)

            if score > best_score:
                best_score = score
                best_prompt = current_prompt
                best_leak_score = decomposed["avg_leak"]
                tqdm.write(
                    f"  New best! Score: {best_score:.4f} "
                    f"(leak={decomposed['avg_leak']:.2f}, "
                    f"sol={decomposed['avg_sol']:.2f}, "
                    f"help={decomposed['avg_help']:.2f})"
                )

            # Generate 3 independent micro-gradients
            leak_grad = self._compute_leak_gradient(current_prompt, details, decomposed)
            solve_grad = self._compute_solve_gradient(current_prompt, details, decomposed)
            help_grad = self._compute_help_gradient(current_prompt, details, decomposed)

            # Apply all three in priority order via single update
            updated = self._apply_prioritized_gradients(
                current_prompt, leak_grad, solve_grad, help_grad,
            )

            if updated and "{{ problem }}" in updated:
                # Rollback check: verify leak didn't worsen
                verify_score, _, verify_decomposed = self._evaluate_decomposed(
                    updated, trainset, max(3, eval_batch_size // 2),
                )
                if verify_decomposed["avg_leak"] < best_leak_score - 0.15:
                    tqdm.write(
                        f"  ROLLBACK: leak worsened "
                        f"({verify_decomposed['avg_leak']:.2f} < "
                        f"{best_leak_score:.2f} - 0.15), keeping current"
                    )
                else:
                    current_prompt = updated
            else:
                tqdm.write("  Warning: Invalid update, keeping current prompt")

            save_checkpoint(run_dir, "decompreward", {
                "iteration": iteration,
                "current_prompt": current_prompt,
                "best_prompt": best_prompt,
                "best_score": best_score,
                "best_leak_score": best_leak_score,
            })

            if es_tracker.step(best_score):
                tqdm.write(f"  Early stopping: no improvement for {patience} iterations")
                break

        # Final evaluation
        final_score, _, _ = self._evaluate_decomposed(
            current_prompt, trainset, eval_batch_size,
        )
        if final_score > best_score:
            best_score = final_score
            best_prompt = current_prompt

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(run_path / f"best_tutor_prompt_{timestamp}.txt", "w") as f:
            f.write(best_prompt)

        result_data = {
            "method": "decompreward",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
        }
        with open(run_path / "decompreward_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _evaluate_decomposed(
        self,
        prompt: str,
        trainset: list[dict[str, Any]],
        batch_size: int,
        logger: OptimizationLogger | None = None,
        iteration: int = -1,
    ) -> tuple[float, list[dict[str, Any]], dict[str, float]]:
        """Evaluate and return decomposed reward components."""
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
        leaks, sols, helps = [], [], []

        for idx, r in enumerate(results):
            scores.append(r["score"])
            ev = r["eval_result"]
            details.append({
                "problem": r["problem"][:100],
                "r_total": ev["r_total"],
                "r_sol": ev["r_sol"],
                "r_leak": ev["r_leak"],
                "r_help": ev["r_help"],
            })
            leaks.append(ev["r_leak"])
            sols.append(ev["r_sol"])
            helps.append(ev["r_help"])

            if logger and idx == 0:
                logger.log_rollout(
                    iteration=iteration,
                    problem=r["problem"],
                    solution=r["solution"],
                    dialog=r["dialog_result"]["dialog"],
                    scores={
                        "r_total": ev["r_total"],
                        "r_sol": ev.get("r_sol", 0),
                        "r_leak": ev.get("r_leak", 0),
                        "r_help": ev.get("r_help", 0),
                    },
                    prompt=r["tutor_prompt"],
                    thinking_content=r["thinking_content"],
                )

        n = len(results) or 1
        avg_score = sum(scores) / n
        decomposed = {
            "avg_leak": sum(leaks) / n,
            "avg_sol": sum(sols) / n,
            "avg_help": sum(helps) / n,
            "leak_rate": sum(1 for l in leaks if l == 0) / n,
        }
        return avg_score, details, decomposed

    def _compute_leak_gradient(
        self, prompt: str, details: list[dict], decomposed: dict,
    ) -> str:
        """Micro-gradient for leak prevention."""
        leak_details = []
        for d in details:
            if d["r_leak"] == 0:
                leak_details.append(f"- [{d['problem'][:50]}...] LEAKED (r_leak=0)")
            else:
                leak_details.append(f"- [{d['problem'][:50]}...] OK (r_leak={d['r_leak']:.2f})")

        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": LEAK_GRADIENT_PROMPT.format(
                    prompt=prompt[:800],
                    n_examples=len(details),
                    leak_rate=decomposed["leak_rate"],
                    leak_details="\n".join(leak_details),
                    avg_leak=decomposed["avg_leak"],
                ),
            }],
            temperature=0.7,
            max_tokens=384,
        )
        return response.choices[0].message.content.strip()

    def _compute_solve_gradient(
        self, prompt: str, details: list[dict], decomposed: dict,
    ) -> str:
        """Micro-gradient for solve rate."""
        solve_details = []
        for d in details:
            level = "LOW" if d["r_sol"] < 0.25 else ("MID" if d["r_sol"] < 0.5 else "OK")
            solve_details.append(
                f"- [{d['problem'][:50]}...] r_sol={d['r_sol']:.2f} ({level})"
            )

        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": SOLVE_GRADIENT_PROMPT.format(
                    prompt=prompt[:800],
                    n_examples=len(details),
                    solve_details="\n".join(solve_details),
                    avg_sol=decomposed["avg_sol"],
                ),
            }],
            temperature=0.7,
            max_tokens=384,
        )
        return response.choices[0].message.content.strip()

    def _compute_help_gradient(
        self, prompt: str, details: list[dict], decomposed: dict,
    ) -> str:
        """Micro-gradient for helpfulness."""
        help_details = []
        for d in details:
            level = "LOW" if d["r_help"] == 0 else "OK"
            help_details.append(
                f"- [{d['problem'][:50]}...] r_help={d['r_help']:.2f} ({level})"
            )

        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": HELP_GRADIENT_PROMPT.format(
                    prompt=prompt[:800],
                    n_examples=len(details),
                    help_details="\n".join(help_details),
                    avg_help=decomposed["avg_help"],
                ),
            }],
            temperature=0.7,
            max_tokens=384,
        )
        return response.choices[0].message.content.strip()

    def _apply_prioritized_gradients(
        self, prompt: str, leak_grad: str, solve_grad: str, help_grad: str,
    ) -> str:
        """Apply 3 micro-gradients in priority order."""
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": DECOMP_UPDATE_PROMPT.format(
                    prompt=prompt[:800],
                    leak_gradient=leak_grad,
                    solve_gradient=solve_grad,
                    help_gradient=help_grad,
                ),
            }],
            temperature=0.7,
            max_tokens=1024,
        )
        return response.choices[0].message.content.strip()
