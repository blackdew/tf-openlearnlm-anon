"""
HintGrad (Progressive Hint + TextGrad Hybrid) adapter for OpenLearnLM.

Combines HintChain's 3-level progressive hint STRUCTURE with TextGrad's
targeted gradient-based optimization. Each hint level + base is independently
optimized using disclosure-aware gradient targeting.

Key insight: Structured scaffolding (NoThink strength) + precise gradient
refinement (Think strength) = balanced performance across conditions.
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

DECOMPOSE_PROMPT = """Analyze this math tutoring system prompt and restructure it into components.

Original prompt:
{prompt}

Create a JSON with these components:
- "base": Core tutoring instructions and anti-leak rules (2-4 sentences)
- "level1_direction": Help students identify problem TYPE (1-2 sentences)
- "level2_concept": Point to KEY CONCEPT to apply (1-2 sentences)
- "level3_specific": Suggest SPECIFIC approach without revealing answer (1-2 sentences)
- "framework": Problem-solving framework (e.g., Polya's method) if applicable (2-4 sentences, or empty)

```json
{{"base": "...", "level1_direction": "...", "level2_concept": "...", "level3_specific": "...", "framework": "..."}}
```"""

COMPONENT_GRADIENT_PROMPT = """You are optimizing the "{component_name}" section of a math tutoring prompt.

Full assembled prompt:
{full_prompt}

Current {component_name}:
{component_text}

Evaluation results ({n_examples} examples):
{eval_summary}

Average score: {avg_score:.4f}
Disclosure analysis: {disc_analysis}

Focus area: {focus}

Provide specific, actionable feedback for improving ONLY the "{component_name}" section.
Do not suggest changes to other sections.{reward_context}"""

COMPONENT_UPDATE_PROMPT = """Update the "{component_name}" section of a math tutoring prompt.

Current text:
{component_text}

Feedback:
{gradient}

Rules:
- Keep it concise ({max_length})
- Must not reveal answers directly
- Maintain the section's specific purpose

Return ONLY the updated text for this section, nothing else."""


class TutoringHintGradAdapter:
    """HintGrad: Progressive Hint Structure + TextGrad Optimization."""

    COMPONENT_SPECS = {
        "base": {"max_length": "3-5 sentences", "focus_default": "anti-leak rules and core principles"},
        "level1_direction": {"max_length": "1-2 sentences", "focus_default": "problem type identification"},
        "level2_concept": {"max_length": "1-2 sentences", "focus_default": "concept guidance"},
        "level3_specific": {"max_length": "1-2 sentences", "focus_default": "specific approach hints"},
        "framework": {"max_length": "2-4 sentences", "focus_default": "problem-solving methodology"},
    }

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
        if not self.enable_thinking:
            return ""
        if self.reward_thinking:
            return (
                "\n\nCONTEXT: The tutoring model uses extended thinking with reward on "
                "thinking. Focus on scaffolding effectiveness rather than leak prevention."
            )
        return (
            "\n\nCONTEXT: The tutoring model uses extended thinking without reward on "
            "thinking. Explicit leak prevention in the prompt is important."
        )

    def run_optimization(
        self,
        seed_prompt: str,
        trainset: list[dict[str, Any]],
        valset: list[dict[str, Any]] | None = None,
        max_iterations: int = 50,
        eval_batch_size: int = 10,
        run_dir: str = "runs/hintgrad",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "hintgrad")

        if checkpoint is not None:
            components = checkpoint["components"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            start_iter = checkpoint["iteration"] + 1
        else:
            tqdm.write("Decomposing seed prompt into components...")
            components = self._decompose(seed_prompt)
            best_prompt = self._assemble(components)
            best_score = float("-inf")
            start_iter = 0

        es_tracker = EarlyStopTracker(patience=patience)

        pbar = tqdm(range(start_iter, max_iterations), desc="HintGrad",
                     initial=start_iter, total=max_iterations)

        for iteration in pbar:
            current_prompt = self._assemble(components)
            score, details = self._evaluate_with_details(
                current_prompt, trainset, eval_batch_size,
                logger=logger, iteration=iteration + 1,
            )
            pbar.set_postfix(score=f"{score:.4f}", best=f"{best_score:.4f}")
            logger.log_iteration(iteration + 1, score, best_score, current_prompt)

            if score > best_score:
                best_score = score
                best_prompt = current_prompt
                tqdm.write(f"  New best! Score: {best_score:.4f}")

            # Determine target component and focus
            target, focus = self._select_target(details)
            disc_analysis = self._analyze_disclosure(details)

            # Compute gradient for target component
            gradient = self._compute_component_gradient(
                target, components, current_prompt, details, score, disc_analysis, focus,
            )

            # Apply gradient to update target
            updated_text = self._apply_component_update(target, components[target], gradient)
            if updated_text:
                old = components[target]
                components[target] = updated_text

                # Validate assembled prompt
                new_prompt = self._assemble(components)
                if "{{ problem }}" not in new_prompt:
                    components[target] = old
                    tqdm.write(f"  Warning: Invalid update to {target}, rolled back")
                else:
                    tqdm.write(f"  Updated: {target} ({focus})")

            save_checkpoint(run_dir, "hintgrad", {
                "iteration": iteration,
                "components": components,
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
            "method": "hintgrad",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
            "components": {k: len(v) for k, v in components.items()},
        }
        with open(run_path / "hintgrad_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _decompose(self, seed_prompt: str) -> dict[str, str]:
        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{"role": "user", "content": DECOMPOSE_PROMPT.format(prompt=seed_prompt)}],
                temperature=0.3, max_tokens=1500,
            )
            parsed = self._parse_json(response.choices[0].message.content.strip())
            return {
                "base": parsed.get("base", seed_prompt),
                "level1_direction": parsed.get("level1_direction",
                    "What type of problem is this? Think about what category it falls into."),
                "level2_concept": parsed.get("level2_concept",
                    "What is the key concept or formula you need here?"),
                "level3_specific": parsed.get("level3_specific",
                    "Try starting with the first step. What do you get?"),
                "framework": parsed.get("framework", ""),
            }
        except Exception as e:
            tqdm.write(f"  Decomposition error: {e}")
            return {
                "base": seed_prompt,
                "level1_direction": "What type of problem is this?",
                "level2_concept": "What is the key concept you need here?",
                "level3_specific": "Try starting with the first step.",
                "framework": "",
            }

    def _assemble(self, components: dict[str, str]) -> str:
        sections = [components["base"].strip()]

        if components.get("framework", "").strip():
            sections.append(f"## Problem-Solving Framework\n{components['framework'].strip()}")

        sections.append(
            "## Progressive Hint Strategy\n"
            "Use these hints progressively — only escalate if the student remains stuck:\n\n"
            f"**Level 1 (Direction):** {components['level1_direction']}\n\n"
            f"**Level 2 (Concept):** {components['level2_concept']}\n\n"
            f"**Level 3 (Specific):** {components['level3_specific']}"
        )
        sections.append("Here is the math problem: {{ problem }}")
        return "\n\n".join(sections)

    def _select_target(self, details: list[dict]) -> tuple[str, str]:
        n = len(details)
        if n == 0:
            return "base", "general improvement"

        leak_rate = sum(1 for d in details if d["r_leak"] == 0) / n
        solve_rate = sum(d["r_sol"] for d in details) / n
        help_rate = sum(d["r_help"] for d in details) / n

        if leak_rate > 0.5:
            return "base", "anti-leak: too many answers leaked"
        if leak_rate > 0.3:
            return "level3_specific", "leak via hints: level 3 too revealing"
        if solve_rate < 0.15:
            return "level2_concept", "low solve: concept guidance ineffective"
        if help_rate < 0.2:
            return "level1_direction", "unhelpful: direction hints too vague"
        if solve_rate < 0.3:
            return "framework", "moderate solve: framework needs improvement"

        # Rotate through components for refinement
        targets = ["base", "level1_direction", "level2_concept", "level3_specific", "framework"]
        return random.choice(targets), "general refinement"

    def _analyze_disclosure(self, details: list[dict]) -> str:
        n = len(details)
        n_leaked = sum(1 for d in details if d["r_leak"] == 0)
        n_low_solve = sum(1 for d in details if d["r_sol"] < 0.25)
        n_unhelpful = sum(1 for d in details if d["r_help"] == 0)
        return (
            f"Leak: {n_leaked}/{n} ({100*n_leaked/n:.0f}%), "
            f"Low solve: {n_low_solve}/{n} ({100*n_low_solve/n:.0f}%), "
            f"Unhelpful: {n_unhelpful}/{n} ({100*n_unhelpful/n:.0f}%)"
        )

    def _compute_component_gradient(self, target, components, full_prompt,
                                     details, avg_score, disc_analysis, focus):
        summary_lines = []
        for d in details:
            flags = []
            if d["r_leak"] == 0: flags.append("LEAKED")
            if d["r_help"] == 0: flags.append("UNHELPFUL")
            if d["r_sol"] < 0.25: flags.append(f"LOW_SOLVE({d['r_sol']:.0%})")
            status = ", ".join(flags) if flags else "OK"
            summary_lines.append(f"- [{d['problem'][:50]}...] score={d['r_total']:.2f} ({status})")

        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{"role": "user", "content": COMPONENT_GRADIENT_PROMPT.format(
                component_name=target,
                full_prompt=full_prompt[:600],
                component_text=components[target],
                eval_summary="\n".join(summary_lines),
                avg_score=avg_score,
                n_examples=len(details),
                disc_analysis=disc_analysis,
                focus=focus,
                reward_context=self._get_reward_context(),
            )}],
            temperature=0.7, max_tokens=512,
        )
        return response.choices[0].message.content.strip()

    def _apply_component_update(self, target, current_text, gradient):
        spec = self.COMPONENT_SPECS.get(target, {"max_length": "2-3 sentences"})
        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{"role": "user", "content": COMPONENT_UPDATE_PROMPT.format(
                    component_name=target,
                    component_text=current_text,
                    gradient=gradient,
                    max_length=spec["max_length"],
                )}],
                temperature=0.5, max_tokens=512,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            return ""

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

    @staticmethod
    def _parse_json(text: str) -> dict:
        match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {}
