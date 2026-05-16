"""
DualLoop (Behavioral Proxy-Guided Optimization) adapter for OpenLearnLM.

Inner loop: TextGrad gradient + apply (every iteration)
Outer loop: Behavioral proxy analysis (every 5 iterations)
  - Extracts question_ratio, avg_disclosure, avg_turns from dialogs via regex
  - Compares to target ranges derived from TextGrad's success pattern
  - Appends priority signals to gradient when proxies are out of range

Targets: r_total is a single scalar — behavioral patterns are not optimized.
Key finding: TextGrad success = question% 12%, disclosure 1.31, 8703 turns.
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
from tr_free_pipeline.early_stopping import EarlyStopTracker
from tr_free_pipeline.dialog_simulator import DialogSimulator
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

# Behavioral proxy targets derived from TextGrad success pattern
PROXY_TARGETS_RESPONSE = {
    "question_ratio": (0.10, 0.20),   # 10-20% of tutor turns should be questions
    "avg_disclosure": (1.0, 1.5),      # Optimal disclosure range
    "avg_turns": (3.0, 6.0),           # Multi-turn dialog target
}
PROXY_TARGETS_THINKING = {
    "question_ratio": (0.08, 0.18),   # TR: thinking assists question generation → slightly lower OK
    "avg_disclosure": (0.8, 1.3),      # TR: naturally lower disclosure → lower target
    "avg_turns": (3.0, 6.0),           # Unchanged (turn count is reward-type independent)
}

OUTER_LOOP_INTERVAL = 5  # Check proxies every N iterations


class TutoringDualLoopAdapter:
    """DualLoop adapter for math tutoring prompt optimization.

    Combines:
    - Inner loop: TextGrad gradient descent (every iteration)
    - Outer loop: Behavioral proxy monitoring (every 5 iterations)
      adjusts gradient priorities based on behavioral metrics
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

    @property
    def proxy_targets(self) -> dict[str, tuple[float, float]]:
        """Return condition-aware proxy targets."""
        return PROXY_TARGETS_THINKING if self.reward_thinking else PROXY_TARGETS_RESPONSE

    def _get_reward_context(self) -> str:
        """Return reward-type context to append to gradients."""
        if not self.enable_thinking:
            return ""
        if self.reward_thinking:
            return (
                "\n\nCONTEXT: The tutoring model uses extended thinking with reward on "
                "thinking process. This naturally reduces answer leakage and improves "
                "reasoning quality. Focus optimization on scaffolding effectiveness "
                "and student engagement rather than leak prevention."
            )
        return (
            "\n\nCONTEXT: The tutoring model uses extended thinking but reward is only "
            "on the response. Explicit leak prevention in the prompt is important since "
            "thinking quality is not directly optimized."
        )

    def run_optimization(
        self,
        seed_prompt: str,
        trainset: list[dict[str, Any]],
        valset: list[dict[str, Any]] | None = None,
        max_iterations: int = 50,
        eval_batch_size: int = 10,
        run_dir: str = "runs/dualloop",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        """Run DualLoop optimization loop."""
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "dualloop")

        current_prompt = seed_prompt
        best_prompt = seed_prompt
        best_score = float("-inf")
        start_iter = 0
        proxy_history: list[dict[str, float]] = []

        if checkpoint is not None:
            current_prompt = checkpoint["current_prompt"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            start_iter = checkpoint["iteration"] + 1
            proxy_history = checkpoint.get("proxy_history", [])

        es_tracker = EarlyStopTracker(patience=patience)

        pbar = tqdm(
            range(start_iter, max_iterations),
            desc="DualLoop",
            initial=start_iter,
            total=max_iterations,
        )

        for iteration in pbar:
            # Evaluate with dialog traces
            score, details, dialogs = self._evaluate_with_traces(
                current_prompt, trainset, eval_batch_size,
                logger=logger, iteration=iteration + 1,
            )
            pbar.set_postfix(score=f"{score:.4f}", best=f"{best_score:.4f}")
            logger.log_iteration(iteration + 1, score, best_score, current_prompt)

            if score > best_score:
                best_score = score
                best_prompt = current_prompt
                tqdm.write(f"  New best! Score: {best_score:.4f}")

            # Extract behavioral proxies (regex-based)
            proxies = self._extract_proxies(dialogs)
            proxy_history.append(proxies)

            # Inner loop: standard TextGrad gradient
            gradient = self._compute_gradient(current_prompt, details, score)

            # Outer loop: adjust gradient priorities
            if (iteration + 1) % OUTER_LOOP_INTERVAL == 0 and len(proxy_history) >= OUTER_LOOP_INTERVAL:
                recent = proxy_history[-OUTER_LOOP_INTERVAL:]
                avg_proxies = self._average_proxies(recent)
                priority_signals = self._compute_priority_signals(avg_proxies)

                if priority_signals:
                    gradient += "\n\nBEHAVIORAL PRIORITIES (based on dialog pattern analysis):\n"
                    gradient += "\n".join(f"- {s}" for s in priority_signals)
                if self.reward_thinking:
                    gradient += (
                        "\n\nNOTE: The model's thinking process naturally reduces disclosure. "
                        "Focus priorities on solve rate improvement rather than leak control."
                    )
                    tqdm.write(
                        f"  Outer loop: q_ratio={avg_proxies['question_ratio']:.2f}, "
                        f"disc={avg_proxies['avg_disclosure']:.2f}, "
                        f"turns={avg_proxies['avg_turns']:.1f}"
                    )
            else:
                # Log proxy values for monitoring
                tqdm.write(
                    f"  Iter {iteration+1}: score={score:.4f}, "
                    f"q_ratio={proxies['question_ratio']:.2f}, "
                    f"disc={proxies['avg_disclosure']:.2f}, "
                    f"turns={proxies['avg_turns']:.1f}"
                )

            # Apply gradient
            updated = self._apply_gradient(current_prompt, gradient)
            if updated and "{{ problem }}" in updated:
                current_prompt = updated
            else:
                tqdm.write("  Warning: Invalid update, keeping current prompt")

            save_checkpoint(run_dir, "dualloop", {
                "iteration": iteration,
                "current_prompt": current_prompt,
                "best_prompt": best_prompt,
                "best_score": best_score,
                "proxy_history": proxy_history,
            })

            if es_tracker.step(best_score):
                tqdm.write(f"  Early stopping: no improvement for {patience} iterations")
                break

        # Final evaluation
        final_score, _, _ = self._evaluate_with_traces(
            current_prompt, trainset, eval_batch_size,
        )
        if final_score > best_score:
            best_score = final_score
            best_prompt = current_prompt

        # Save best prompt
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prompt_filename = f"best_tutor_prompt_{timestamp}.txt"
        with open(run_path / prompt_filename, "w") as f:
            f.write(best_prompt)

        result_data = {
            "method": "dualloop",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
            "final_proxies": proxy_history[-1] if proxy_history else {},
        }
        with open(run_path / "dualloop_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _extract_proxies(self, dialogs: list[str]) -> dict[str, float]:
        """Extract behavioral proxy metrics from dialog texts via regex."""
        all_question_ratios = []
        all_disc_levels = []
        all_turn_counts = []

        for dialog_text in dialogs:
            lines = dialog_text.split("\n")
            tutor_lines = [
                l for l in lines
                if l.lower().startswith(("tutor:", "assistant:", "teacher:"))
            ]
            student_lines = [
                l for l in lines
                if l.lower().startswith(("student:", "user:"))
            ]

            n_turns = len(tutor_lines) + len(student_lines)
            all_turn_counts.append(n_turns)

            # Question ratio: tutor turns that contain "?"
            if tutor_lines:
                n_questions = sum(1 for l in tutor_lines if "?" in l)
                all_question_ratios.append(n_questions / len(tutor_lines))
            else:
                all_question_ratios.append(0.0)

            # Disclosure level (simplified)
            tutor_text = " ".join(tutor_lines)
            disc = self._estimate_disclosure(tutor_text)
            all_disc_levels.append(disc)

        return {
            "question_ratio": sum(all_question_ratios) / len(all_question_ratios) if all_question_ratios else 0.0,
            "avg_disclosure": sum(all_disc_levels) / len(all_disc_levels) if all_disc_levels else 0.0,
            "avg_turns": sum(all_turn_counts) / len(all_turn_counts) if all_turn_counts else 0.0,
        }

    @staticmethod
    def _estimate_disclosure(tutor_text: str) -> float:
        """Estimate disclosure level from tutor text."""
        if not tutor_text:
            return 0.0

        # Level 4: answer revealed
        if re.search(r"(?:answer|result|solution)\s+is\s+\S+", tutor_text, re.IGNORECASE):
            return 4.0
        if re.search(r"(?:equals?|=)\s*-?\d+", tutor_text, re.IGNORECASE):
            return 3.5

        # Level 3: key step revealed
        if re.search(r"(?:first|step \d),?\s+(?:you\s+)?(?:should|can|need)", tutor_text, re.IGNORECASE):
            return 3.0
        if re.search(r"(?:substitut|factor|simplif|expand)", tutor_text, re.IGNORECASE):
            return 2.5

        # Level 1-2: general guidance
        has_question = "?" in tutor_text
        has_hint = bool(re.search(r"(?:think about|consider|what if|try|hint)", tutor_text, re.IGNORECASE))
        if has_question and has_hint:
            return 1.5
        if has_question or has_hint:
            return 1.0

        return 0.0

    @staticmethod
    def _average_proxies(proxy_list: list[dict[str, float]]) -> dict[str, float]:
        """Average proxy values over multiple iterations."""
        keys = proxy_list[0].keys()
        return {
            k: sum(p[k] for p in proxy_list) / len(proxy_list)
            for k in keys
        }

    def _compute_priority_signals(self, avg_proxies: dict[str, float]) -> list[str]:
        """Generate priority signals based on proxy-target gaps."""
        signals = []
        for metric, (lo, hi) in self.proxy_targets.items():
            val = avg_proxies.get(metric, 0.0)
            if val < lo:
                if metric == "question_ratio":
                    signals.append(
                        f"INCREASE QUESTIONS: Only {val:.0%} of tutor turns ask questions "
                        f"(target: ≥{lo:.0%}). Add more guiding questions instead of explanations."
                    )
                elif metric == "avg_disclosure":
                    signals.append(
                        f"INCREASE HINTS: Disclosure too low ({val:.1f}, target: ≥{lo}). "
                        "Provide more progressive hints to help stuck students."
                    )
                elif metric == "avg_turns":
                    signals.append(
                        f"EXTEND DIALOG: Too few turns ({val:.1f}, target: ≥{lo}). "
                        "Encourage multi-turn dialog by asking follow-up questions."
                    )
            elif val > hi:
                if metric == "question_ratio":
                    signals.append(
                        f"REDUCE QUESTIONS: {val:.0%} question rate is too high "
                        f"(target: ≤{hi:.0%}). Balance with substantive guidance."
                    )
                elif metric == "avg_disclosure":
                    signals.append(
                        f"REDUCE DISCLOSURE: Level {val:.1f} is too high (target: ≤{hi}). "
                        "Replace direct explanations with guiding questions."
                    )
                elif metric == "avg_turns":
                    signals.append(
                        f"SHORTEN DIALOG: Too many turns ({val:.1f}, target: ≤{hi}). "
                        "Be more targeted in guidance to resolve faster."
                    )
        return signals

    def _evaluate_with_traces(
        self,
        prompt: str,
        trainset: list[dict[str, Any]],
        batch_size: int,
        logger: OptimizationLogger | None = None,
        iteration: int = -1,
    ) -> tuple[float, list[dict[str, Any]], list[str]]:
        """Evaluate a prompt and return details + dialog texts."""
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
        dialog_texts = []

        for idx, r in enumerate(results):
            scores.append(r["score"])
            details.append({
                "problem": r["problem"][:100],
                "r_total": r["eval_result"]["r_total"],
                "r_sol": r["eval_result"]["r_sol"],
                "r_leak": r["eval_result"]["r_leak"],
                "r_help": r["eval_result"]["r_help"],
            })
            dialog = r["dialog_result"].get("dialog", [])
            dialog_texts.append(self._format_dialog_text(dialog))

            if logger and idx == 0:
                logger.log_rollout(
                    iteration=iteration,
                    problem=r["problem"],
                    solution=r["solution"],
                    dialog=dialog,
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
        return avg_score, details, dialog_texts

    def _compute_gradient(
        self, prompt: str, details: list[dict[str, Any]], avg_score: float,
    ) -> str:
        """Compute textual gradient from evaluation results."""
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

        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": GRADIENT_PROMPT.format(
                    prompt=prompt[:800],
                    eval_summary="\n".join(summary_lines),
                    avg_score=avg_score,
                    n_examples=len(details),
                ),
            }],
            temperature=0.7,
            max_tokens=512,
        )
        gradient = response.choices[0].message.content.strip()
        return gradient + self._get_reward_context()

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

    @staticmethod
    def _format_dialog_text(dialog: list[dict[str, str]]) -> str:
        if not dialog:
            return "(no dialog)"
        lines = []
        for turn in dialog:
            role = turn.get("role", "unknown").capitalize()
            content = turn.get("content", "")
            lines.append(f"{role}: {content}")
        return "\n".join(lines)
