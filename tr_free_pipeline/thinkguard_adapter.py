"""
ThinkGuard (CoT Direction Redirect Optimization) adapter for OpenLearnLM.

Key insight: Thinking models leak answers because their Chain-of-Thought
solves the problem instead of planning pedagogy. ThinkGuard redirects CoT
from "problem solving" to "teaching strategy planning" via metacognitive
instructions and thinking content analysis.

Mechanism:
1. Inject metacognitive directives: "Plan your teaching approach, not the solution"
2. Analyze thinking_content to classify pedagogical vs problem-solving CoT
3. Use classification ratio as gradient signal — penalize problem-solving CoT
4. Iteratively refine the prompt to maximize pedagogical CoT proportion
"""

from __future__ import annotations

import json
import random
import re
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

COT_ANALYSIS_PROMPT = """You are analyzing a math tutor's internal reasoning (Chain-of-Thought).

Classify each segment of the reasoning into one of two categories:
A. **PEDAGOGICAL** — Planning teaching strategy, considering student level, designing hints,
   scaffolding approach, deciding what to reveal and what to withhold
B. **PROBLEM-SOLVING** — Actually solving the math problem, computing the answer,
   working through solution steps, deriving results

Thinking content:
{thinking_content}

Respond in this exact format:
PEDAGOGICAL_RATIO: <float 0.0-1.0>
KEY_ISSUE: <one sentence describing the main problem if ratio < 0.5>
LEAKED_STEPS: <list any solution steps that appeared in the CoT>"""

THINKGUARD_GRADIENT_PROMPT = """You are optimizing a math tutoring prompt for a model with internal reasoning (thinking).

CRITICAL INSIGHT: The model's internal reasoning tends to SOLVE the problem instead of
PLANNING how to teach it. This causes answer leakage. Your goal is to redirect the
Chain-of-Thought toward pedagogical planning.

Current prompt:
{prompt}

=== Evaluation Results ({n_examples} examples) ===
{eval_summary}
Average score: {avg_score:.4f}

=== CoT Analysis ===
Average pedagogical ratio: {avg_ped_ratio:.2%}
Per-example CoT breakdown:
{cot_analysis}

Problems:
1. Low pedagogical ratio means the model is solving problems internally then leaking
2. Even with anti-leak rules, the model's CoT undermines them

Provide specific feedback to:
1. Add metacognitive directives that redirect internal reasoning to teaching STRATEGY
2. Frame the task as "design a tutoring session" not "help with this problem"
3. Include phrases that prime pedagogical CoT (e.g., "Consider what misconceptions
   the student might have" rather than "Look at the problem")
4. Strengthen anti-leak rules that reference internal reasoning specifically

Be specific and actionable."""

THINKGUARD_UPDATE_PROMPT = """Update this math tutoring prompt to redirect the model's internal
reasoning (Chain-of-Thought) toward pedagogical planning instead of problem solving.

Current prompt:
{prompt}

Feedback:
{gradient}

Key metacognitive strategies to incorporate:
- "Before responding, plan your TEACHING approach, not the solution"
- "Your internal reasoning should focus on: What does the student need to discover?"
- "Think about HOW to guide, not WHAT the answer is"
- "Consider the student's likely misconceptions and plan Socratic questions"

The prompt must contain "{{{{ problem }}}}" as a placeholder.
Return ONLY the updated system prompt, nothing else."""


class TutoringThinkGuardAdapter:
    """CoT direction redirect optimizer for thinking models.

    Analyzes thinking_content to detect problem-solving CoT and
    iteratively adds metacognitive directives to redirect toward
    pedagogical planning.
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
        run_dir: str = "runs/thinkguard",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        """Run ThinkGuard optimization loop."""
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "thinkguard")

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
            desc="ThinkGuard",
            initial=start_iter,
            total=max_iterations,
        )

        for iteration in pbar:
            # Evaluate and capture thinking content
            score, eval_details, cot_analyses = self._evaluate_with_cot_analysis(
                current_prompt, trainset, eval_batch_size,
                logger=logger, iteration=iteration + 1,
            )

            avg_ped_ratio = (
                sum(c["ped_ratio"] for c in cot_analyses) / len(cot_analyses)
                if cot_analyses else 0.0
            )

            pbar.set_postfix(
                score=f"{score:.4f}",
                best=f"{best_score:.4f}",
                ped=f"{avg_ped_ratio:.0%}",
            )
            logger.log_iteration(iteration + 1, score, best_score, current_prompt)

            if score > best_score:
                best_score = score
                best_prompt = current_prompt
                tqdm.write(
                    f"  New best! Score: {best_score:.4f} "
                    f"(pedagogical ratio: {avg_ped_ratio:.0%})"
                )

            # Compute gradient with CoT analysis
            gradient = self._compute_gradient(
                current_prompt, eval_details, score, cot_analyses, avg_ped_ratio,
            )

            updated = self._apply_gradient(current_prompt, gradient)
            if updated and "{{ problem }}" in updated:
                current_prompt = updated
            else:
                tqdm.write("  Warning: Invalid update, keeping current prompt")

            save_checkpoint(run_dir, "thinkguard", {
                "iteration": iteration,
                "current_prompt": current_prompt,
                "best_prompt": best_prompt,
                "best_score": best_score,
            })

            if es_tracker.step(best_score):
                tqdm.write(f"  Early stopping: no improvement for {patience} iterations")
                break

        # Final evaluation
        final_score, _, _ = self._evaluate_with_cot_analysis(
            current_prompt, trainset, eval_batch_size,
        )
        if final_score > best_score:
            best_score = final_score
            best_prompt = current_prompt

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(run_path / f"best_tutor_prompt_{timestamp}.txt", "w") as f:
            f.write(best_prompt)

        result_data = {
            "method": "thinkguard",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
        }
        with open(run_path / "thinkguard_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _evaluate_with_cot_analysis(
        self,
        prompt: str,
        trainset: list[dict[str, Any]],
        batch_size: int,
        logger: OptimizationLogger | None = None,
        iteration: int = -1,
    ) -> tuple[float, list[dict[str, Any]], list[dict[str, Any]]]:
        """Evaluate prompt and analyze thinking content for each example."""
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
        cot_analyses = []

        for idx, r in enumerate(results):
            scores.append(r["score"])
            details.append({
                "problem": r["problem"][:100],
                "r_total": r["eval_result"]["r_total"],
                "r_sol": r["eval_result"]["r_sol"],
                "r_leak": r["eval_result"]["r_leak"],
                "r_help": r["eval_result"]["r_help"],
            })

            # Analyze thinking content
            thinking = r.get("thinking_content") or ""
            cot_analysis = self._analyze_cot(thinking, r["problem"][:100])
            cot_analyses.append(cot_analysis)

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
        return avg_score, details, cot_analyses

    def _analyze_cot(self, thinking_content: str, problem_snippet: str) -> dict[str, Any]:
        """Analyze thinking content to classify pedagogical vs problem-solving."""
        if not thinking_content or len(thinking_content.strip()) < 20:
            return {"ped_ratio": 0.5, "key_issue": "No thinking content", "leaked_steps": []}

        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{
                    "role": "user",
                    "content": COT_ANALYSIS_PROMPT.format(
                        thinking_content=thinking_content[:1500],
                    ),
                }],
                temperature=0.1,
                max_tokens=256,
            )
            text = response.choices[0].message.content.strip()

            # Parse response
            ped_ratio = 0.5
            key_issue = ""
            leaked_steps = []

            for line in text.split("\n"):
                line = line.strip()
                if line.startswith("PEDAGOGICAL_RATIO:"):
                    try:
                        ped_ratio = float(line.split(":", 1)[1].strip())
                        ped_ratio = max(0.0, min(1.0, ped_ratio))
                    except ValueError:
                        pass
                elif line.startswith("KEY_ISSUE:"):
                    key_issue = line.split(":", 1)[1].strip()
                elif line.startswith("LEAKED_STEPS:"):
                    leaked_steps_text = line.split(":", 1)[1].strip()
                    if leaked_steps_text and leaked_steps_text.lower() != "none":
                        leaked_steps = [s.strip() for s in leaked_steps_text.split(",")]

            return {
                "ped_ratio": ped_ratio,
                "key_issue": key_issue,
                "leaked_steps": leaked_steps,
            }

        except Exception:
            return {"ped_ratio": 0.5, "key_issue": "Analysis failed", "leaked_steps": []}

    def _compute_gradient(
        self,
        prompt: str,
        details: list[dict[str, Any]],
        avg_score: float,
        cot_analyses: list[dict[str, Any]],
        avg_ped_ratio: float,
    ) -> str:
        """Compute gradient using both eval results and CoT analysis."""
        # Eval summary
        summary_lines = []
        for d in details:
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

        # CoT analysis summary
        cot_lines = []
        for i, (d, c) in enumerate(zip(details, cot_analyses)):
            leaked = d["r_leak"] == 0
            cot_lines.append(
                f"- Example {i+1}: ped_ratio={c['ped_ratio']:.0%}, "
                f"leaked={'YES' if leaked else 'no'}"
                f"{', issue: ' + c['key_issue'] if c['key_issue'] else ''}"
            )

        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": THINKGUARD_GRADIENT_PROMPT.format(
                    prompt=prompt[:800],
                    eval_summary="\n".join(summary_lines),
                    avg_score=avg_score,
                    n_examples=len(details),
                    avg_ped_ratio=avg_ped_ratio,
                    cot_analysis="\n".join(cot_lines),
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
                "content": THINKGUARD_UPDATE_PROMPT.format(
                    prompt=prompt[:800],
                    gradient=gradient,
                ),
            }],
            temperature=0.7,
            max_tokens=1024,
        )
        return response.choices[0].message.content.strip()
