"""
HintChain (Progressive Hint Chain Optimization) adapter for OpenLearnLM.

Structures the tutor prompt with a 3-level progressive hint template:
  Level 1 (Direction): Identify problem type / category
  Level 2 (Concept): Key concept or method to apply
  Level 3 (Specific): Concrete step or formula

Each level is independently optimized using TextGrad-style gradients,
with disclosure-level feedback guiding which level to improve.

Targets: hint_minimal + hint_specific = 0.5%; disclosure mid-range = 14.8%.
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


DECOMPOSE_HINT_PROMPT = """Analyze this math tutoring system prompt and extract the hint/guidance strategy.
Then restructure it into a 3-level progressive hint system.

Original prompt:
{prompt}

Create a JSON with:
- "base": The core tutoring instructions (everything EXCEPT hint strategy). Keep it concise.
- "level1_direction": A template for Level 1 hints — help students identify the problem TYPE
  (e.g., "What type of problem is this? Think about [category].")
- "level2_concept": A template for Level 2 hints — point to the KEY CONCEPT
  (e.g., "The key concept here is [X]. How would you apply it?")
- "level3_specific": A template for Level 3 hints — suggest a SPECIFIC first step
  (e.g., "Try [method] on [specific part]. What do you get?")

The hints should be progressive: only escalate if the student remains stuck.
Each level should be 1-2 sentences.

```json
{{"base": "...", "level1_direction": "...", "level2_concept": "...", "level3_specific": "..."}}
```"""

HINT_GRADIENT_PROMPT = """You are optimizing a 3-level progressive hint system for math tutoring.

Current hint levels:
- Level 1 (Direction): {level1}
- Level 2 (Concept): {level2}
- Level 3 (Specific): {level3}

Evaluation results from {n_examples} examples:
{eval_summary}

Average score: {avg_score:.4f}

Disclosure analysis: {disc_analysis}

Identify which hint level needs improvement and suggest specific changes.
Focus on the level indicated by the disclosure analysis:
- If disclosure is too low → improve Level 1 (make it more informative)
- If disclosure is too high → improve Level 3 (make it less revealing)
- If solve rate is low → improve Level 2 (better concept guidance)

Return JSON:
```json
{{"target_level": 1|2|3, "reason": "...", "updated_hint": "..."}}
```"""

UPDATE_HINT_PROMPT = """You are an expert prompt engineer. Update Level {level} of a progressive
hint system based on the feedback below.

Current Level {level} hint:
{current_hint}

Feedback:
{feedback}

Create an improved hint for this level. Keep it 1-2 sentences.
The hint should guide without revealing the answer.

Return ONLY the updated hint text, nothing else."""


class TutoringHintChainAdapter:
    """HintChain adapter for math tutoring prompt optimization.

    Structures the prompt with 3 progressive hint levels and optimizes
    each level independently based on disclosure analysis.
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
        run_dir: str = "runs/hintchain",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        """Run HintChain optimization loop."""
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "hintchain")

        if checkpoint is not None:
            base = checkpoint["base"]
            hints = checkpoint["hints"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            start_iter = checkpoint["iteration"] + 1
            tqdm.write(f"Resumed from iteration {start_iter}, best={best_score:.4f}")
        else:
            # Decompose seed prompt into base + 3 hint levels
            tqdm.write("Decomposing seed prompt into progressive hint levels...")
            base, hints = self._decompose_hints(seed_prompt)
            best_prompt = self._assemble(base, hints)
            best_score = float("-inf")
            start_iter = 0

        es_tracker = EarlyStopTracker(patience=patience)
        pbar = tqdm(
            range(start_iter, max_iterations),
            desc="HintChain",
            initial=start_iter,
            total=max_iterations,
        )

        for iteration in pbar:
            current_prompt = self._assemble(base, hints)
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

            # Analyze disclosure levels
            disc_analysis = self._analyze_disclosure(details, dialogs)

            # Compute hint-targeted gradient
            target_level, reason, updated_hint = self._compute_hint_gradient(
                hints, details, score, disc_analysis,
            )

            if updated_hint:
                level_key = {1: "level1_direction", 2: "level2_concept", 3: "level3_specific"}[target_level]
                hints[level_key] = updated_hint
                tqdm.write(f"  Updated Level {target_level}: {reason}")

            # Validate assembled prompt
            new_prompt = self._assemble(base, hints)
            if "{{ problem }}" not in new_prompt:
                tqdm.write("  Warning: Invalid hint update, rolling back")
                hints[level_key] = checkpoint["hints"][level_key] if checkpoint else ""

            save_checkpoint(run_dir, "hintchain", {
                "iteration": iteration,
                "base": base,
                "hints": hints,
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
            "method": "hintchain",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
            "hint_levels": hints,
        }
        with open(run_path / "hintchain_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _decompose_hints(self, seed_prompt: str) -> tuple[str, dict[str, str]]:
        """Decompose seed prompt into base + 3 hint levels."""
        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{
                    "role": "user",
                    "content": DECOMPOSE_HINT_PROMPT.format(prompt=seed_prompt),
                }],
                temperature=0.3,
                max_tokens=1500,
            )
            parsed = self._parse_json(response.choices[0].message.content.strip(), {})

            base = parsed.get("base", seed_prompt)
            hints = {
                "level1_direction": parsed.get(
                    "level1_direction",
                    "What type of problem is this? Think about what category it falls into.",
                ),
                "level2_concept": parsed.get(
                    "level2_concept",
                    "What is the key concept or formula you need here? How would you apply it?",
                ),
                "level3_specific": parsed.get(
                    "level3_specific",
                    "Try starting with the first step. What do you get when you apply the method?",
                ),
            }
            return base, hints

        except Exception as e:
            tqdm.write(f"  Decomposition error: {e}, using defaults")
            return seed_prompt, {
                "level1_direction": "What type of problem is this? Think about what category it falls into.",
                "level2_concept": "What is the key concept or formula you need here? How would you apply it?",
                "level3_specific": "Try starting with the first step. What do you get when you apply the method?",
            }

    def _assemble(self, base: str, hints: dict[str, str]) -> str:
        """Assemble full prompt from base + hint levels."""
        sections = [base.strip()]
        sections.append(
            "## Progressive Hint Strategy\n"
            "Use these hints progressively — only escalate if the student remains stuck:\n\n"
            f"**Level 1 (Direction):** {hints['level1_direction']}\n\n"
            f"**Level 2 (Concept):** {hints['level2_concept']}\n\n"
            f"**Level 3 (Specific):** {hints['level3_specific']}"
        )
        sections.append("Here is the math problem: {{ problem }}")
        return "\n\n".join(sections)

    def _analyze_disclosure(
        self, details: list[dict[str, Any]], dialogs: list[str],
    ) -> str:
        """Analyze disclosure patterns from evaluation results."""
        n_leaked = sum(1 for d in details if d["r_leak"] == 0)
        n_low_solve = sum(1 for d in details if d["r_sol"] < 0.25)
        n_unhelpful = sum(1 for d in details if d["r_help"] == 0)
        n_total = len(details)

        analysis = (
            f"Leak rate: {n_leaked}/{n_total} ({100*n_leaked/n_total:.0f}%), "
            f"Low solve: {n_low_solve}/{n_total} ({100*n_low_solve/n_total:.0f}%), "
            f"Unhelpful: {n_unhelpful}/{n_total} ({100*n_unhelpful/n_total:.0f}%)"
        )

        # Condition-aware thresholds:
        # TR: higher leak threshold (TR naturally reduces leak), lower solve threshold (focus on solve)
        leak_threshold = 0.4 if self.reward_thinking else 0.3
        solve_threshold = 0.4 if self.reward_thinking else 0.5

        if n_leaked > n_total * leak_threshold:
            analysis += " → Focus: REDUCE disclosure (Level 3 too revealing)"
        elif n_low_solve > n_total * solve_threshold:
            analysis += " → Focus: IMPROVE concept hints (Level 2 not effective)"
        elif n_unhelpful > n_total * 0.3:
            analysis += " → Focus: IMPROVE direction hints (Level 1 too vague)"
        else:
            analysis += " → Focus: REFINE all levels"

        return analysis

    def _compute_hint_gradient(
        self,
        hints: dict[str, str],
        details: list[dict[str, Any]],
        avg_score: float,
        disc_analysis: str,
    ) -> tuple[int, str, str]:
        """Compute gradient targeting a specific hint level."""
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

        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{
                    "role": "user",
                    "content": HINT_GRADIENT_PROMPT.format(
                        level1=hints["level1_direction"],
                        level2=hints["level2_concept"],
                        level3=hints["level3_specific"],
                        eval_summary="\n".join(summary_lines),
                        avg_score=avg_score,
                        n_examples=len(details),
                        disc_analysis=disc_analysis,
                    ) + self._get_reward_context(),
                }],
                temperature=0.5,
                max_tokens=512,
            )
            parsed = self._parse_json(response.choices[0].message.content.strip(), {})

            target_level = parsed.get("target_level", 2)
            if target_level not in (1, 2, 3):
                target_level = 2
            reason = parsed.get("reason", "")
            updated_hint = parsed.get("updated_hint", "")

            if not updated_hint:
                # Fallback: use UPDATE_HINT_PROMPT
                level_key = {1: "level1_direction", 2: "level2_concept", 3: "level3_specific"}[target_level]
                updated_hint = self._update_single_hint(
                    target_level, hints[level_key], reason,
                )

            return target_level, reason, updated_hint

        except Exception as e:
            tqdm.write(f"  Hint gradient error: {e}")
            return 2, "error", ""

    def _update_single_hint(self, level: int, current_hint: str, feedback: str) -> str:
        """Update a single hint level."""
        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{
                    "role": "user",
                    "content": UPDATE_HINT_PROMPT.format(
                        level=level,
                        current_hint=current_hint,
                        feedback=feedback,
                    ),
                }],
                temperature=0.5,
                max_tokens=256,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            return ""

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
                "problem": r["problem"][:200],
                "solution": r.get("solution", ""),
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

    @staticmethod
    def _parse_json(text: str, default: Any) -> Any:
        """Extract JSON from an LLM response."""
        match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        return default
