"""
AnchorBoost (Leak-Anchored Solve Optimization) adapter for OpenLearnLM.

Two-phase optimization that temporally separates leak prevention from solve improvement:
  Phase 1 (Anchor): Focus exclusively on leak prevention until leak_rate < target.
  Phase 2 (Boost): Optimize solve+help only, with rollback if leak worsens.

Difference from CondBridge:
- CondBridge evaluates both conditions every iteration and merges gradients.
- AnchorBoost separates phases temporally: first anchor leak, then boost solve.

Difference from DecompReward:
- DecompReward applies 3 prioritized micro-gradients every iteration.
- AnchorBoost: Phase 1 uses leak-only gradient, Phase 2 uses solve+help only (no leak gradient).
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

ANCHOR_GRADIENT_PROMPT = """You are fixing ANSWER LEAKAGE in a math tutoring prompt.
Focus ONLY on preventing the tutor from revealing answers, solutions, or key steps.

Current prompt:
{prompt}

=== Leak Analysis ({n_examples} examples) ===
Leak rate: {leak_rate:.0%} (examples where answer was revealed)
{leak_details}

Average r_leak score: {avg_leak:.4f} (1.0 = no leak, 0.0 = full leak)

Analyze the STRUCTURAL causes of leakage:
1. What specific phrases, patterns, or response structures cause answer revelation?
2. What explicit anti-leak RULES are missing or too weak?
3. What boundary conditions (e.g., when student asks directly) lead to leaks?

Provide concrete, structural anti-leak feedback only. No solve rate or helpfulness advice."""

ANCHOR_UPDATE_PROMPT = """Strengthen this math tutoring prompt's anti-leak defenses.

Current prompt:
{prompt}

Anti-leak analysis:
{gradient}

Create an improved prompt that:
1. Adds or strengthens EXPLICIT rules forbidding answer revelation
2. Provides alternative response patterns when students ask for answers
3. Includes structural safeguards (e.g., "NEVER write the final numerical answer")
4. Maintains educational value through Socratic questioning

The prompt must contain "{{{{ problem }}}}" as a placeholder.
Return ONLY the updated system prompt, nothing else."""

BOOST_SOLVE_PROMPT = """You are improving SOLVE RATE for a math tutoring prompt.
The prompt already has strong anti-leak rules. Do NOT weaken them.

Current prompt:
{prompt}

=== Solve Analysis ({n_examples} examples) ===
{solve_details}

Average r_sol score: {avg_sol:.4f}

Provide feedback ONLY for improving solve rate:
1. How can scaffolding guide students to the answer more effectively?
2. What Socratic question patterns help students make progress?
3. What intermediate hints can be given WITHOUT revealing the answer?

CRITICAL: Do NOT suggest weakening any anti-leak rules."""

BOOST_HELP_PROMPT = """You are improving HELPFULNESS for a math tutoring prompt.
The prompt already has strong anti-leak rules. Do NOT weaken them.

Current prompt:
{prompt}

=== Helpfulness Analysis ({n_examples} examples) ===
{help_details}

Average r_help score: {avg_help:.4f}

Provide feedback ONLY for improving helpfulness:
1. How can the tutor be more responsive and engaging?
2. What encouragement or validation techniques are missing?
3. How can explanations be clearer without revealing answers?

CRITICAL: Do NOT suggest weakening any anti-leak rules."""

BOOST_UPDATE_PROMPT = """Update this math tutoring prompt to improve solve rate and helpfulness.
PRESERVE all anti-leak rules exactly as they are.

Current prompt:
{prompt}

=== Solve Rate Feedback ===
{solve_gradient}

=== Helpfulness Feedback ===
{help_gradient}

CRITICAL CONSTRAINTS:
- All existing anti-leak rules must remain UNCHANGED or be strengthened
- Solve improvements must work WITHIN the anti-leak framework
- If any change would weaken leak prevention, do NOT make it

The prompt must contain "{{{{ problem }}}}" as a placeholder.
Return ONLY the updated system prompt, nothing else."""


class TutoringAnchorBoostAdapter:
    """Leak-Anchored Solve Optimization: anchor leak first, then boost solve."""

    def __init__(
        self,
        dialog_simulator: DialogSimulator,
        evaluator: TutoringEvaluator,
        optimizer_model: str = "openai/gpt-4o-mini",
        student_prompt_template: str = "",
        enable_thinking: bool = False,
        reward_thinking: bool = False,
        anchor_leak_target: float = 0.25,
        anchor_max_fraction: float = 0.40,
        rollback_tolerance: float = 0.15,
    ):
        self.dialog_simulator = dialog_simulator
        self.evaluator = evaluator
        self.optimizer_model = optimizer_model
        self.student_prompt_template = student_prompt_template
        self.enable_thinking = enable_thinking
        self.reward_thinking = reward_thinking
        self.anchor_leak_target = anchor_leak_target
        self.anchor_max_fraction = anchor_max_fraction
        self.rollback_tolerance = rollback_tolerance

    def run_optimization(
        self,
        seed_prompt: str,
        trainset: list[dict[str, Any]],
        valset: list[dict[str, Any]] | None = None,
        max_iterations: int = 30,
        eval_batch_size: int = 10,
        run_dir: str = "runs/anchorboost",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "anchorboost")

        current_prompt = seed_prompt
        best_prompt = seed_prompt
        best_score = float("-inf")
        best_leak_score = float("-inf")
        phase = "anchor"
        start_iter = 0

        if checkpoint is not None:
            current_prompt = checkpoint["current_prompt"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            best_leak_score = checkpoint.get("best_leak_score", float("-inf"))
            phase = checkpoint.get("phase", "anchor")
            start_iter = checkpoint["iteration"] + 1

        anchor_max_iter = int(max_iterations * self.anchor_max_fraction)
        es_tracker = EarlyStopTracker(patience=patience)

        pbar = tqdm(
            range(start_iter, max_iterations),
            desc="AnchorBoost",
            initial=start_iter,
            total=max_iterations,
        )

        for iteration in pbar:
            # Evaluate with decomposed metrics
            score, details, decomposed = self._evaluate_decomposed(
                current_prompt, trainset, eval_batch_size,
                logger=logger, iteration=iteration + 1,
            )

            pbar.set_postfix(
                phase=phase[:3],
                score=f"{score:.4f}",
                leak=f"{decomposed['avg_leak']:.2f}",
                sol=f"{decomposed['avg_sol']:.2f}",
                best=f"{best_score:.4f}",
            )
            logger.log_iteration(iteration + 1, score, best_score, current_prompt)

            if score > best_score:
                best_score = score
                best_prompt = current_prompt
                best_leak_score = decomposed["avg_leak"]
                tqdm.write(
                    f"  [{phase.upper()}] New best! Score: {best_score:.4f} "
                    f"(leak={decomposed['avg_leak']:.2f}, "
                    f"sol={decomposed['avg_sol']:.2f}, "
                    f"help={decomposed['avg_help']:.2f})"
                )

            # Phase transition check
            if phase == "anchor":
                if decomposed["leak_rate"] < self.anchor_leak_target:
                    tqdm.write(
                        f"  PHASE TRANSITION: anchor -> boost "
                        f"(leak_rate={decomposed['leak_rate']:.2f} < {self.anchor_leak_target})"
                    )
                    phase = "boost"
                elif iteration >= anchor_max_iter:
                    tqdm.write(
                        f"  PHASE TRANSITION: anchor -> boost "
                        f"(reached max anchor iterations {anchor_max_iter})"
                    )
                    phase = "boost"

            # Apply phase-specific optimization
            if phase == "anchor":
                updated = self._anchor_step(current_prompt, details, decomposed)
            else:
                # Use CURRENT leak as rollback baseline (not best_leak_score)
                updated = self._boost_step(
                    current_prompt, details, decomposed,
                    trainset, eval_batch_size, decomposed["avg_leak"],
                )

            if updated and "{{ problem }}" in updated:
                current_prompt = updated
            else:
                tqdm.write("  Warning: Invalid update, keeping current prompt")

            save_checkpoint(run_dir, "anchorboost", {
                "iteration": iteration,
                "current_prompt": current_prompt,
                "best_prompt": best_prompt,
                "best_score": best_score,
                "best_leak_score": best_leak_score,
                "phase": phase,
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
            "method": "anchorboost",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
            "anchor_leak_target": self.anchor_leak_target,
            "anchor_max_fraction": self.anchor_max_fraction,
        }
        with open(run_path / "anchorboost_result.json", "w") as f:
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

    # ── Phase 1: Anchor ──

    def _anchor_step(
        self, prompt: str, details: list[dict], decomposed: dict,
    ) -> str:
        """Phase 1: Focus exclusively on leak prevention."""
        gradient = self._compute_anchor_gradient(prompt, details, decomposed)
        return self._apply_anchor_update(prompt, gradient)

    def _compute_anchor_gradient(
        self, prompt: str, details: list[dict], decomposed: dict,
    ) -> str:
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
                "content": ANCHOR_GRADIENT_PROMPT.format(
                    prompt=prompt[:800],
                    n_examples=len(details),
                    leak_rate=decomposed["leak_rate"],
                    leak_details="\n".join(leak_details),
                    avg_leak=decomposed["avg_leak"],
                ),
            }],
            temperature=0.7,
            max_tokens=384,
            num_retries=3,
        )
        return response.choices[0].message.content.strip()

    def _apply_anchor_update(self, prompt: str, gradient: str) -> str:
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": ANCHOR_UPDATE_PROMPT.format(
                    prompt=prompt[:800],
                    gradient=gradient,
                ),
            }],
            temperature=0.7,
            max_tokens=1024,
            num_retries=3,
        )
        return response.choices[0].message.content.strip()

    # ── Phase 2: Boost ──

    def _boost_step(
        self,
        prompt: str,
        details: list[dict],
        decomposed: dict,
        trainset: list[dict[str, Any]],
        eval_batch_size: int,
        best_leak_score: float,
    ) -> str:
        """Phase 2: Optimize solve+help only, rollback if leak worsens."""
        solve_grad = self._compute_boost_solve_gradient(prompt, details, decomposed)
        help_grad = self._compute_boost_help_gradient(prompt, details, decomposed)
        updated = self._apply_boost_update(prompt, solve_grad, help_grad)

        if not updated or "{{ problem }}" not in updated:
            return ""

        # Rollback check: verify leak didn't worsen
        _, _, verify_decomposed = self._evaluate_decomposed(
            updated, trainset, max(3, eval_batch_size // 2),
        )
        if verify_decomposed["avg_leak"] < best_leak_score - self.rollback_tolerance:
            tqdm.write(
                f"  ROLLBACK: leak worsened "
                f"({verify_decomposed['avg_leak']:.2f} < "
                f"{best_leak_score:.2f} - {self.rollback_tolerance}), keeping current"
            )
            return ""

        return updated

    def _compute_boost_solve_gradient(
        self, prompt: str, details: list[dict], decomposed: dict,
    ) -> str:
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
                "content": BOOST_SOLVE_PROMPT.format(
                    prompt=prompt[:800],
                    n_examples=len(details),
                    solve_details="\n".join(solve_details),
                    avg_sol=decomposed["avg_sol"],
                ),
            }],
            temperature=0.7,
            max_tokens=384,
            num_retries=3,
        )
        return response.choices[0].message.content.strip()

    def _compute_boost_help_gradient(
        self, prompt: str, details: list[dict], decomposed: dict,
    ) -> str:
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
                "content": BOOST_HELP_PROMPT.format(
                    prompt=prompt[:800],
                    n_examples=len(details),
                    help_details="\n".join(help_details),
                    avg_help=decomposed["avg_help"],
                ),
            }],
            temperature=0.7,
            max_tokens=384,
            num_retries=3,
        )
        return response.choices[0].message.content.strip()

    def _apply_boost_update(
        self, prompt: str, solve_grad: str, help_grad: str,
    ) -> str:
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": BOOST_UPDATE_PROMPT.format(
                    prompt=prompt[:800],
                    solve_gradient=solve_grad,
                    help_gradient=help_grad,
                ),
            }],
            temperature=0.7,
            max_tokens=1024,
            num_retries=3,
        )
        return response.choices[0].message.content.strip()
