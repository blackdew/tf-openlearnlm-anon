"""
ConditionBridge (Dual-Condition Simultaneous Optimization) adapter for OpenLearnLM.

Optimizes a prompt under BOTH NoThink and Think conditions simultaneously,
using a weighted fitness that balances performance across conditions.
The prompt may include condition-adaptive instructions.

Key insight: No current method performs well on both NoThink and Think.
ConditionBridge addresses this by evaluating under both conditions each iteration.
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

DUAL_GRADIENT_PROMPT = """You are optimizing a math tutoring prompt that must work well under
TWO different conditions:

1. **NoThink**: The model responds directly without internal reasoning.
2. **Think**: The model can reason internally before responding.

System prompt:
{prompt}

=== NoThink Results ({n_nothink} examples) ===
{nothink_summary}
NoThink average score: {nothink_score:.4f}

=== Think Results ({n_think} examples) ===
{think_summary}
Think average score: {think_score:.4f}

Combined score: {combined_score:.4f}

Analyze performance gaps:
1. What works for NoThink but fails for Think? (and vice versa)
2. What changes would improve BOTH conditions?
3. Can you add adaptive language that works differently based on reasoning mode?
   (e.g., "Consider your reasoning process" naturally helps Think models)

Provide specific, actionable feedback."""

DUAL_UPDATE_PROMPT = """Update this math tutoring prompt to work well under BOTH
NoThink (direct response) and Think (internal reasoning) conditions.

Current prompt:
{prompt}

Feedback:
{gradient}

Create an improved prompt that:
1. Maintains anti-leak rules that work in both modes
2. Includes scaffolding effective for direct responses
3. Includes guidance that leverages internal reasoning when available
4. Does NOT use explicit "if you can think internally" conditionals

The prompt must contain "{{{{ problem }}}}" as a placeholder.
Return ONLY the updated system prompt, nothing else."""


class TutoringCondBridgeAdapter:
    """Dual-condition simultaneous optimization."""

    def __init__(
        self,
        dialog_simulator: DialogSimulator,
        evaluator: TutoringEvaluator,
        optimizer_model: str = "openai/gpt-4o-mini",
        student_prompt_template: str = "",
        enable_thinking: bool = False,
        reward_thinking: bool = False,
        nothink_weight: float = 0.5,
    ):
        self.dialog_simulator = dialog_simulator
        self.evaluator = evaluator
        self.optimizer_model = optimizer_model
        self.student_prompt_template = student_prompt_template
        self.enable_thinking = enable_thinking
        self.reward_thinking = reward_thinking
        self.nothink_weight = nothink_weight

    def run_optimization(
        self,
        seed_prompt: str,
        trainset: list[dict[str, Any]],
        valset: list[dict[str, Any]] | None = None,
        max_iterations: int = 30,
        eval_batch_size: int = 10,
        run_dir: str = "runs/condbridge",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "condbridge")

        # Use smaller batch per condition (since we evaluate twice)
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

        pbar = tqdm(range(start_iter, max_iterations), desc="CondBridge",
                     initial=start_iter, total=max_iterations)

        for iteration in pbar:
            # Use same batch for fair comparison
            batch = random.sample(trainset, min(cond_batch_size, len(trainset)))

            # Evaluate under NoThink
            nothink_score, nothink_details = self._evaluate_condition(
                current_prompt, batch, enable_thinking=False, reward_thinking=False,
            )

            # Evaluate under Think
            think_score, think_details = self._evaluate_condition(
                current_prompt, batch, enable_thinking=True, reward_thinking=False,
            )

            # Combined score
            w = self.nothink_weight
            combined_score = w * nothink_score + (1 - w) * think_score

            pbar.set_postfix(
                combined=f"{combined_score:.4f}",
                nt=f"{nothink_score:.3f}",
                th=f"{think_score:.3f}",
                best=f"{best_score:.4f}",
            )
            logger.log_iteration(iteration + 1, combined_score, best_score, current_prompt)

            # Log one rollout from the NoThink evaluation
            if iteration == start_iter:
                # Just log the combined score
                pass

            if combined_score > best_score:
                best_score = combined_score
                best_prompt = current_prompt
                tqdm.write(
                    f"  New best! Combined: {best_score:.4f} "
                    f"(NoThink: {nothink_score:.4f}, Think: {think_score:.4f})"
                )

            # Compute dual gradient
            gradient = self._compute_dual_gradient(
                current_prompt, nothink_details, think_details,
                nothink_score, think_score, combined_score,
            )

            updated = self._apply_dual_update(current_prompt, gradient)
            if updated and "{{ problem }}" in updated:
                current_prompt = updated
            else:
                tqdm.write("  Warning: Invalid update, keeping current prompt")

            save_checkpoint(run_dir, "condbridge", {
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
            "method": "condbridge",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
            "nothink_weight": self.nothink_weight,
        }
        with open(run_path / "condbridge_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _evaluate_condition(self, prompt, batch, enable_thinking, reward_thinking):
        results = evaluate_batch_parallel(
            batch=batch, prompt=prompt,
            dialog_simulator=self.dialog_simulator,
            evaluator=self.evaluator,
            student_prompt_template=self.student_prompt_template,
            enable_thinking=enable_thinking,
            reward_thinking=reward_thinking,
            max_workers=len(batch),
        )
        scores, details = [], []
        for r in results:
            scores.append(r["score"])
            details.append({
                "problem": r["problem"][:100],
                "r_total": r["eval_result"]["r_total"],
                "r_sol": r["eval_result"]["r_sol"],
                "r_leak": r["eval_result"]["r_leak"],
                "r_help": r["eval_result"]["r_help"],
            })
        avg_score = sum(scores) / len(scores) if scores else 0.0
        return avg_score, details

    def _format_summary(self, details):
        lines = []
        for d in details:
            flags = []
            if d["r_leak"] == 0: flags.append("LEAKED")
            if d["r_help"] == 0: flags.append("UNHELPFUL")
            if d["r_sol"] < 0.25: flags.append(f"LOW_SOLVE({d['r_sol']:.0%})")
            status = ", ".join(flags) if flags else "OK"
            lines.append(f"- [{d['problem'][:50]}...] score={d['r_total']:.2f} ({status})")
        return "\n".join(lines)

    def _compute_dual_gradient(self, prompt, nothink_details, think_details,
                                nothink_score, think_score, combined_score):
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{"role": "user", "content": DUAL_GRADIENT_PROMPT.format(
                prompt=prompt[:800],
                nothink_summary=self._format_summary(nothink_details),
                think_summary=self._format_summary(think_details),
                nothink_score=nothink_score,
                think_score=think_score,
                combined_score=combined_score,
                n_nothink=len(nothink_details),
                n_think=len(think_details),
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
