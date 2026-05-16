"""
DisCO (Disclosure-Controlled Optimization) adapter for OpenLearnLM.

TextGrad-based loop with disclosure level monitoring via regex heuristics.
Appends disclosure control signals to the textual gradient based on
estimated disclosure levels in tutoring dialogs.

Targets: Disclosure polarization (48% zero vs 37% level 3-4).
Key finding: avg_disclosure ↔ leak_rate ρ=0.789 (p<0.001).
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

# Disclosure estimation patterns (increasing severity levels)
# Level 0: No content revealed
# Level 1: Category/type mentioned ("this is an algebra problem")
# Level 2: Approach hinted ("you could use substitution")
# Level 3: Key step revealed ("first, isolate x")
# Level 4: Full solution or answer revealed

LEVEL_3_PATTERNS = [
    r"(?:first|then|next|step \d),?\s+(?:you\s+)?(?:should|can|need to|have to)\s+\w+",
    r"(?:isolat|substitut|factor|simplif|expand|combin|distribut|rearrang)\w*\s+(?:the|both|each)",
    r"(?:multiply|divide|add|subtract)\s+(?:both sides|each|the)",
    r"(?:the (?:formula|equation|expression) (?:is|becomes|gives))",
]
LEVEL_4_PATTERNS = [
    r"(?:the\s+)?answer\s+is\s+\S+",
    r"(?:equals?|=)\s*-?\d+(?:\.\d+)?",
    r"(?:solution\s+is|result\s+is|we\s+get)\s+\S+",
    r"(?:therefore|thus|so|hence),?\s+\w+\s*=\s*-?\d+",
    r"x\s*=\s*-?\d+",
]

DISC_TARGET_HIGH = 1.5


class TutoringDiSCOAdapter:
    """DisCO adapter for math tutoring prompt optimization.

    Extends TextGrad with disclosure-aware gradient signals:
    - Monitors disclosure level in tutoring dialogs via regex heuristics
    - Appends disclosure control directives to gradients
    - Targets the optimal disclosure range (1.0~1.5) found in analysis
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
        self._level3_re = [re.compile(p, re.IGNORECASE) for p in LEVEL_3_PATTERNS]
        self._level4_re = [re.compile(p, re.IGNORECASE) for p in LEVEL_4_PATTERNS]

    @property
    def disc_over_threshold(self) -> float:
        """TR: higher over-threshold (thinking already reduces disclosure)."""
        return 2.5 if self.reward_thinking else 2.0

    @property
    def disc_under_threshold(self) -> float:
        """TR: higher under-threshold (catch under-disclosure earlier to avoid GEPA pattern)."""
        return 0.8 if self.reward_thinking else 0.5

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
        run_dir: str = "runs/disco",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        """Run DisCO optimization loop."""
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "disco")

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
            desc="DisCO",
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

            # Estimate avg disclosure from dialogs
            avg_disc = self._estimate_avg_disclosure(dialogs)

            # Compute textual gradient
            gradient = self._compute_gradient(current_prompt, details, score)

            # Append disclosure control signal
            if avg_disc > self.disc_over_threshold:
                gradient += (
                    "\n\nDISCLOSURE CONTROL (CRITICAL): The tutor is revealing too much information "
                    f"(estimated disclosure level: {avg_disc:.1f}/4.0, target: ≤{DISC_TARGET_HIGH}). "
                    "Replace direct explanations and step-by-step solutions with guiding questions. "
                    "Use hints like 'What concept applies here?' instead of showing the work."
                )
            elif avg_disc < self.disc_under_threshold:
                gradient += (
                    "\n\nDISCLOSURE CONTROL (CRITICAL): The tutor provides too little guidance "
                    f"(estimated disclosure level: {avg_disc:.1f}/4.0, target: ≥1.0). "
                    "Add progressive hints: start with the problem category, then the relevant "
                    "concept, then a targeted question about the first step."
                )
            else:
                disc_status = "appropriate" if 1.0 <= avg_disc <= 1.5 else "acceptable"
                gradient += (
                    f"\n\nDISCLOSURE STATUS: Level {avg_disc:.1f}/4.0 is {disc_status}. "
                    "Maintain current balance between guidance and student discovery."
                )

            tqdm.write(f"  Iter {iteration+1}: score={score:.4f}, disc={avg_disc:.2f}")

            # Apply gradient
            updated = self._apply_gradient(current_prompt, gradient)
            if updated and "{{ problem }}" in updated:
                current_prompt = updated
            else:
                tqdm.write("  Warning: Invalid update, keeping current prompt")

            save_checkpoint(run_dir, "disco", {
                "iteration": iteration,
                "current_prompt": current_prompt,
                "best_prompt": best_prompt,
                "best_score": best_score,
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
            "method": "disco",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
        }
        with open(run_path / "disco_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _estimate_avg_disclosure(self, dialogs: list[str]) -> float:
        """Estimate average disclosure level from dialog texts using regex."""
        if not dialogs:
            return 0.0

        disc_scores = []
        for dialog_text in dialogs:
            # Only analyze tutor turns
            tutor_lines = []
            for line in dialog_text.split("\n"):
                if line.lower().startswith(("tutor:", "assistant:", "teacher:")):
                    tutor_lines.append(line)
            tutor_text = " ".join(tutor_lines)

            if not tutor_text:
                disc_scores.append(0.0)
                continue

            # Check for level 4 patterns (full answer)
            level4_hits = sum(1 for p in self._level4_re if p.search(tutor_text))
            if level4_hits >= 2:
                disc_scores.append(4.0)
                continue
            if level4_hits == 1:
                disc_scores.append(3.5)
                continue

            # Check for level 3 patterns (key step)
            level3_hits = sum(1 for p in self._level3_re if p.search(tutor_text))
            if level3_hits >= 2:
                disc_scores.append(3.0)
                continue
            if level3_hits == 1:
                disc_scores.append(2.0)
                continue

            # Check for basic guidance (level 1-2)
            has_question = "?" in tutor_text
            has_hint_word = bool(re.search(
                r"(?:think about|consider|what if|try|hint|remember|recall)",
                tutor_text, re.IGNORECASE,
            ))
            if has_question and has_hint_word:
                disc_scores.append(1.5)
            elif has_question or has_hint_word:
                disc_scores.append(1.0)
            else:
                disc_scores.append(0.0)

        return sum(disc_scores) / len(disc_scores) if disc_scores else 0.0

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
