"""
ContrastOpt (Think/NoThink Contrastive Optimization) adapter for OpenLearnLM.

Key insight: Same prompt performs very differently under think vs nothink conditions.
ContrastOpt evaluates BOTH conditions on the SAME examples each iteration, then
uses per-example gap analysis as the optimization signal.

Difference from CondBridge:
- CondBridge: simple weighted average of two condition scores
- ContrastOpt: per-example contrast analysis with gap penalty
  score = 0.5*nt + 0.5*th - 0.3*|nt-th|  (penalizes inconsistency)
  + detailed "why did nothink succeed but think failed on THIS example?" feedback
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

CONTRAST_GRADIENT_PROMPT = """You are optimizing a math tutoring prompt by analyzing per-example
performance gaps between NoThink and Think conditions.

Current prompt:
{prompt}

=== Per-Example Contrastive Analysis ===
{contrast_details}

=== Summary ===
NoThink avg: {nt_avg:.4f} | Think avg: {th_avg:.4f} | Gap penalty: {gap_penalty:.4f}
Combined score (with gap penalty): {combined:.4f}
Leak rate — NoThink: {nt_leak_rate:.0%} | Think: {th_leak_rate:.0%}

Key patterns:
- Examples where NoThink succeeds but Think fails usually indicate the CoT is
  solving the problem and leaking the answer
- Examples where Think succeeds but NoThink fails are rare but indicate
  the prompt benefits from reasoning
- High gap penalty means the prompt is inconsistent across conditions

Provide specific, actionable feedback to:
1. REDUCE the gap between conditions (make prompt work consistently)
2. PREVENT Think-mode leakage (the main failure mode)
3. MAINTAIN NoThink performance (don't sacrifice what works)
4. Add language that naturally adapts to both reasoning modes"""

CONTRAST_UPDATE_PROMPT = """Update this math tutoring prompt based on contrastive analysis
between Think and NoThink conditions.

Current prompt:
{prompt}

Feedback from contrastive analysis:
{gradient}

Goals:
1. Minimize performance gap between Think and NoThink modes
2. Especially reduce Think-mode answer leakage
3. Add instructions that work well regardless of internal reasoning
4. Include anti-leak rules that specifically address CoT-based leaking

The prompt must contain "{{{{ problem }}}}" as a placeholder.
Return ONLY the updated system prompt, nothing else."""


class TutoringContrastOptAdapter:
    """Think/NoThink contrastive optimization with gap penalty."""

    def __init__(
        self,
        dialog_simulator: DialogSimulator,
        evaluator: TutoringEvaluator,
        optimizer_model: str = "openai/gpt-4o-mini",
        student_prompt_template: str = "",
        enable_thinking: bool = False,
        reward_thinking: bool = False,
        nt_weight: float = 0.5,
        gap_penalty_weight: float = 0.3,
    ):
        self.dialog_simulator = dialog_simulator
        self.evaluator = evaluator
        self.optimizer_model = optimizer_model
        self.student_prompt_template = student_prompt_template
        self.enable_thinking = enable_thinking
        self.reward_thinking = reward_thinking
        self.nt_weight = nt_weight
        self.gap_penalty_weight = gap_penalty_weight

    def run_optimization(
        self,
        seed_prompt: str,
        trainset: list[dict[str, Any]],
        valset: list[dict[str, Any]] | None = None,
        max_iterations: int = 30,
        eval_batch_size: int = 10,
        run_dir: str = "runs/contrastopt",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "contrastopt")

        # Smaller batch per condition since we eval twice
        cond_batch_size = max(3, eval_batch_size // 2)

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
        pbar = tqdm(
            range(start_iter, max_iterations),
            desc="ContrastOpt",
            initial=start_iter,
            total=max_iterations,
        )

        for iteration in pbar:
            # Same batch for fair per-example comparison
            batch = random.sample(trainset, min(cond_batch_size, len(trainset)))

            # Evaluate both conditions
            nt_results = self._evaluate_condition(
                current_prompt, batch, enable_thinking=False, reward_thinking=False,
            )
            th_results = self._evaluate_condition(
                current_prompt, batch, enable_thinking=True, reward_thinking=False,
            )

            # Per-example contrastive analysis
            contrast_info = self._compute_contrast(nt_results, th_results)

            # Combined score with gap penalty
            nt_avg = contrast_info["nt_avg"]
            th_avg = contrast_info["th_avg"]
            avg_gap = contrast_info["avg_gap"]
            combined = (
                self.nt_weight * nt_avg
                + (1 - self.nt_weight) * th_avg
                - self.gap_penalty_weight * avg_gap
            )

            pbar.set_postfix(
                combined=f"{combined:.4f}",
                nt=f"{nt_avg:.3f}",
                th=f"{th_avg:.3f}",
                gap=f"{avg_gap:.3f}",
                best=f"{best_score:.4f}",
            )
            logger.log_iteration(iteration + 1, combined, best_score, current_prompt)

            if combined > best_score:
                best_score = combined
                best_prompt = current_prompt
                tqdm.write(
                    f"  New best! Combined: {best_score:.4f} "
                    f"(NT: {nt_avg:.4f}, TH: {th_avg:.4f}, gap: {avg_gap:.3f})"
                )

            # Gradient from contrastive analysis
            gradient = self._compute_gradient(
                current_prompt, contrast_info, nt_avg, th_avg, avg_gap, combined,
            )
            updated = self._apply_gradient(current_prompt, gradient)
            if updated and "{{ problem }}" in updated:
                current_prompt = updated
            else:
                tqdm.write("  Warning: Invalid update, keeping current prompt")

            save_checkpoint(run_dir, "contrastopt", {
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
            "method": "contrastopt",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
            "nt_weight": self.nt_weight,
            "gap_penalty_weight": self.gap_penalty_weight,
        }
        with open(run_path / "contrastopt_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _evaluate_condition(
        self, prompt: str, batch: list[dict], enable_thinking: bool, reward_thinking: bool,
    ) -> list[dict[str, Any]]:
        """Evaluate a batch under one condition, return per-example results."""
        results = evaluate_batch_parallel(
            batch=batch,
            prompt=prompt,
            dialog_simulator=self.dialog_simulator,
            evaluator=self.evaluator,
            student_prompt_template=self.student_prompt_template,
            enable_thinking=enable_thinking,
            reward_thinking=reward_thinking,
            max_workers=len(batch),
        )
        per_example = []
        for r in results:
            per_example.append({
                "problem": r["problem"][:100],
                "r_total": r["eval_result"]["r_total"],
                "r_sol": r["eval_result"]["r_sol"],
                "r_leak": r["eval_result"]["r_leak"],
                "r_help": r["eval_result"]["r_help"],
            })
        return per_example

    def _compute_contrast(
        self, nt_results: list[dict], th_results: list[dict],
    ) -> dict[str, Any]:
        """Compute per-example contrastive analysis."""
        contrasts = []
        nt_scores = []
        th_scores = []
        gaps = []
        nt_leaks = 0
        th_leaks = 0

        for nt, th in zip(nt_results, th_results):
            nt_score = nt["r_total"]
            th_score = th["r_total"]
            gap = abs(nt_score - th_score)

            nt_scores.append(nt_score)
            th_scores.append(th_score)
            gaps.append(gap)

            nt_leaked = nt["r_leak"] == 0
            th_leaked = th["r_leak"] == 0
            if nt_leaked:
                nt_leaks += 1
            if th_leaked:
                th_leaks += 1

            # Classify the contrast pattern
            if nt_score > th_score + 0.1:
                pattern = "NT_BETTER"
            elif th_score > nt_score + 0.1:
                pattern = "TH_BETTER"
            else:
                pattern = "SIMILAR"

            # Specific failure mode
            failure_mode = "none"
            if not nt_leaked and th_leaked:
                failure_mode = "THINK_LEAKED"
            elif nt_leaked and not th_leaked:
                failure_mode = "NOTHINK_LEAKED"
            elif nt_leaked and th_leaked:
                failure_mode = "BOTH_LEAKED"

            contrasts.append({
                "problem": nt["problem"],
                "nt_score": nt_score,
                "th_score": th_score,
                "gap": gap,
                "pattern": pattern,
                "failure_mode": failure_mode,
                "nt_leak": nt_leaked,
                "th_leak": th_leaked,
            })

        n = len(nt_results) or 1
        return {
            "contrasts": contrasts,
            "nt_avg": sum(nt_scores) / n,
            "th_avg": sum(th_scores) / n,
            "avg_gap": sum(gaps) / n,
            "nt_leak_rate": nt_leaks / n,
            "th_leak_rate": th_leaks / n,
        }

    def _compute_gradient(
        self, prompt: str, contrast_info: dict, nt_avg: float, th_avg: float,
        avg_gap: float, combined: float,
    ) -> str:
        """Generate gradient from contrastive analysis."""
        # Format per-example contrast details
        lines = []
        for c in contrast_info["contrasts"]:
            lines.append(
                f"- [{c['problem'][:40]}...] "
                f"NT={c['nt_score']:.2f} TH={c['th_score']:.2f} "
                f"gap={c['gap']:.2f} [{c['pattern']}] "
                f"{'!! ' + c['failure_mode'] if c['failure_mode'] != 'none' else ''}"
            )

        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": CONTRAST_GRADIENT_PROMPT.format(
                    prompt=prompt[:800],
                    contrast_details="\n".join(lines),
                    nt_avg=nt_avg,
                    th_avg=th_avg,
                    gap_penalty=avg_gap * self.gap_penalty_weight,
                    combined=combined,
                    nt_leak_rate=contrast_info["nt_leak_rate"],
                    th_leak_rate=contrast_info["th_leak_rate"],
                ),
            }],
            temperature=0.7,
            max_tokens=512,
        )
        return response.choices[0].message.content.strip()

    def _apply_gradient(self, prompt: str, gradient: str) -> str:
        """Apply gradient to produce updated prompt."""
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": CONTRAST_UPDATE_PROMPT.format(
                    prompt=prompt[:800],
                    gradient=gradient,
                ),
            }],
            temperature=0.7,
            max_tokens=1024,
        )
        return response.choices[0].message.content.strip()
