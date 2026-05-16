"""
PrincipleHint (Principle-Grounded Progressive Hint) adapter for OpenLearnLM.

Combines promptdistill's principle extraction with hintgrad's component structure:
  Phase 0: Extract abstract principles from best nothink prompts (one-time).
  Phase 1: Map principles to 5 components (base, L1, L2, L3, framework) for initialization.
  Phase 2: HintGrad-style component optimization with principle fidelity checks.

Difference from HintGrad:
- HintGrad uses generic decomposition of the seed prompt.
- PrincipleHint initializes components from nothink principles + fidelity validation.

Difference from PromptDistill:
- PromptDistill produces a monolithic prompt and iterates on it.
- PrincipleHint decomposes into 5 independently optimized components.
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

PRINCIPLE_EXTRACTION_PROMPT = """You are analyzing the best-performing math tutoring prompts that were
optimized for a model WITHOUT internal reasoning (NoThink mode).

These prompts achieve excellent results because they cannot leak answers through
Chain-of-Thought reasoning. Your goal is to extract ABSTRACT PRINCIPLES, not
concrete phrases.

Top NoThink prompts with their scores:
{prompts_with_scores}

Extract 5-8 abstract pedagogical principles that explain WHY these prompts work.
For each principle, explain:
- The principle in one sentence
- Why it prevents answer leakage
- How it enables effective tutoring
- An example of how it manifests in the prompts

Focus on TRANSFERABLE principles that could work even when the model has
internal reasoning capability. Avoid copying specific phrases."""

PRINCIPLE_INIT_PROMPT = """You are initializing a structured math tutoring prompt from abstract principles.

=== Extracted Principles ===
{principles}

Map these principles into a JSON with 5 components:
- "base": Core tutoring instructions and anti-leak rules grounded in the principles (3-5 sentences)
- "level1_direction": Help students identify problem TYPE, using principle-based guidance (1-2 sentences)
- "level2_concept": Point to KEY CONCEPT to apply, principle-grounded (1-2 sentences)
- "level3_specific": Suggest SPECIFIC approach without revealing answer, principle-grounded (1-2 sentences)
- "framework": Problem-solving framework derived from the principles (2-4 sentences, or empty)
- "principle_map": For each component, list which principles (by number) it embodies

Each component should explicitly reflect the extracted principles.

```json
{{"base": "...", "level1_direction": "...", "level2_concept": "...", "level3_specific": "...", "framework": "...", "principle_map": {{"base": [1,2,3], "level1_direction": [4], ...}}}}
```"""

PRINCIPLE_COMPONENT_GRADIENT_PROMPT = """You are optimizing the "{component_name}" section of a principle-grounded tutoring prompt.

Full assembled prompt:
{full_prompt}

Current {component_name}:
{component_text}

=== Governing Principles (for this component) ===
{relevant_principles}

Evaluation results ({n_examples} examples):
{eval_summary}

Average score: {avg_score:.4f}
Disclosure analysis: {disc_analysis}

Focus area: {focus}

Provide specific feedback for improving ONLY the "{component_name}" section.
Improvements must ALIGN with the governing principles listed above.
Do not suggest changes that would violate any principle.{reward_context}"""

PRINCIPLE_COMPONENT_UPDATE_PROMPT = """Update the "{component_name}" section of a principle-grounded tutoring prompt.

Current text:
{component_text}

Feedback:
{gradient}

=== Governing Principles ===
{relevant_principles}

Rules:
- Keep it concise ({max_length})
- Must not reveal answers directly
- Must remain faithful to the governing principles
- Maintain the section's specific purpose

Return ONLY the updated text for this section, nothing else."""

PRINCIPLE_FIDELITY_CHECK_PROMPT = """Rate how faithfully this tutoring prompt component embodies its governing principles.

Component "{component_name}":
{component_text}

Governing principles:
{relevant_principles}

Rate fidelity on a scale of 1-10:
- 1-3: Component contradicts or ignores principles
- 4-5: Partial alignment, key principles missing
- 6-7: Good alignment, minor gaps
- 8-10: Excellent alignment, principles well-embodied

Return ONLY a JSON object:
```json
{{"fidelity_score": <number>, "reason": "<brief explanation>"}}
```"""


class TutoringPrincipleHintAdapter:
    """Principle-Grounded Progressive Hint optimizer."""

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
        fidelity_threshold: float = 6.0,
    ):
        self.dialog_simulator = dialog_simulator
        self.evaluator = evaluator
        self.optimizer_model = optimizer_model
        self.student_prompt_template = student_prompt_template
        self.enable_thinking = enable_thinking
        self.reward_thinking = reward_thinking
        self.fidelity_threshold = fidelity_threshold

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
        run_dir: str = "runs/principlehint",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "principlehint")

        if checkpoint is not None:
            components = checkpoint["components"]
            principles = checkpoint.get("principles", "")
            principle_map = checkpoint.get("principle_map", {})
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            start_iter = checkpoint["iteration"] + 1
        else:
            # Phase 0: Collect nothink prompts and extract principles
            tqdm.write("Phase 0: Collecting best NoThink prompts...")
            nothink_prompts = self._collect_nothink_prompts()
            tqdm.write(f"  Found {len(nothink_prompts)} NoThink prompts")

            if len(nothink_prompts) >= 2:
                tqdm.write("Phase 0: Extracting abstract principles...")
                principles = self._extract_principles(nothink_prompts)
            else:
                tqdm.write("  Not enough NoThink prompts, using empty principles")
                principles = ""

            # Phase 1: Initialize components from principles
            if principles:
                tqdm.write("Phase 1: Initializing components from principles...")
                components, principle_map = self._initialize_from_principles(principles)
            else:
                tqdm.write("Phase 1: Falling back to generic decomposition...")
                components = self._decompose_fallback(seed_prompt)
                principle_map = {}

            best_prompt = self._assemble(components)
            best_score = float("-inf")
            start_iter = 0

        # Phase 2: Component-wise optimization with fidelity checks
        es_tracker = EarlyStopTracker(patience=patience)
        pbar = tqdm(
            range(start_iter, max_iterations),
            desc="PrincipleHint",
            initial=start_iter,
            total=max_iterations,
        )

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

            # Select target component and focus
            target, focus = self._select_target(details)
            disc_analysis = self._analyze_disclosure(details)

            # Get relevant principles for this component
            relevant_principles = self._get_relevant_principles(
                target, principles, principle_map,
            )

            # Compute gradient for target component
            gradient = self._compute_component_gradient(
                target, components, current_prompt, details,
                score, disc_analysis, focus, relevant_principles,
            )

            # Apply gradient
            updated_text = self._apply_component_update(
                target, components[target], gradient, relevant_principles,
            )

            if updated_text:
                # Fidelity check before accepting
                if relevant_principles and principles:
                    fidelity = self._check_fidelity(target, updated_text, relevant_principles)
                    if fidelity < self.fidelity_threshold:
                        tqdm.write(
                            f"  REJECTED: {target} fidelity {fidelity:.1f} < "
                            f"{self.fidelity_threshold} threshold"
                        )
                        continue

                old = components[target]
                components[target] = updated_text

                new_prompt = self._assemble(components)
                if "{{ problem }}" not in new_prompt:
                    components[target] = old
                    tqdm.write(f"  Warning: Invalid update to {target}, rolled back")
                else:
                    tqdm.write(f"  Updated: {target} ({focus})")

            save_checkpoint(run_dir, "principlehint", {
                "iteration": iteration,
                "components": components,
                "principles": principles,
                "principle_map": principle_map,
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
            "method": "principlehint",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
            "components": {k: len(v) for k, v in components.items()},
            "fidelity_threshold": self.fidelity_threshold,
        }
        with open(run_path / "principlehint_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    # ── Phase 0: Principle extraction (reused from promptdistill) ──

    def _collect_nothink_prompts(self) -> list[dict[str, Any]]:
        """Collect best prompts from nothink experiment runs."""
        collected = []

        for runs_base in ["runs/tf-free-published", "runs/tf-free-proposed",
                          "runs/tf-free", "runs/tf-free-v2-legacy-published"]:
            runs_dir = Path(runs_base)
            if not runs_dir.exists():
                continue

            for method_dir in sorted(runs_dir.iterdir()):
                if not method_dir.is_dir():
                    continue
                dir_name = method_dir.name.lower()
                if "nothink" not in dir_name:
                    continue

                eval_dir = method_dir / "eval_general"
                score_info = {}
                if eval_dir.exists():
                    for f in eval_dir.glob("eval_results_*.json"):
                        try:
                            data = json.loads(f.read_text())
                            score_info = {
                                "r_total": data.get("reward_metrics", {}).get("r_total", -2),
                                "leak_rate": data.get("paper_metrics", {}).get("leak_rate", 1),
                            }
                            break
                        except (json.JSONDecodeError, KeyError):
                            continue
                    if not score_info:
                        metrics_file = eval_dir / "metrics.json"
                        if metrics_file.exists():
                            try:
                                data = json.loads(metrics_file.read_text())
                                score_info = {
                                    "r_total": data.get("reward_metrics", {}).get("r_total", -2),
                                    "leak_rate": data.get("paper_metrics", {}).get("leak_rate", 1),
                                }
                            except (json.JSONDecodeError, KeyError):
                                pass

                prompt_text = None
                for ts_dir in sorted(method_dir.glob("[0-9]*_n*"), reverse=True):
                    for pf in sorted(ts_dir.glob("best_tutor_prompt_*.txt"), reverse=True):
                        try:
                            prompt_text = pf.read_text().strip()
                            break
                        except OSError:
                            continue
                    if prompt_text:
                        break

                if prompt_text and score_info:
                    collected.append({
                        "method": method_dir.name,
                        "prompt": prompt_text,
                        **score_info,
                    })

        collected.sort(key=lambda x: x.get("r_total", -2), reverse=True)
        return collected

    def _extract_principles(self, collected: list[dict]) -> str:
        """Extract abstract principles from top nothink prompts."""
        top_k = collected[:min(8, len(collected))]
        prompts_text = []
        for i, c in enumerate(top_k):
            prompts_text.append(
                f"--- #{i+1}: {c['method']} (r_total={c['r_total']:.4f}, "
                f"leak_rate={c['leak_rate']:.2f}) ---\n"
                f"{c['prompt'][:600]}"
            )

        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{
                    "role": "user",
                    "content": PRINCIPLE_EXTRACTION_PROMPT.format(
                        prompts_with_scores="\n\n".join(prompts_text),
                    ),
                }],
                temperature=0.3,
                max_tokens=1024,
                num_retries=3,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            tqdm.write(f"  Principle extraction error: {e}")
            return ""

    # ── Phase 1: Principle-based component initialization ──

    def _initialize_from_principles(
        self, principles: str,
    ) -> tuple[dict[str, str], dict[str, list[int]]]:
        """Initialize components from extracted principles."""
        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{
                    "role": "user",
                    "content": PRINCIPLE_INIT_PROMPT.format(principles=principles),
                }],
                temperature=0.3,
                max_tokens=1500,
                num_retries=3,
            )
            parsed = self._parse_json(response.choices[0].message.content.strip())

            principle_map = parsed.pop("principle_map", {})

            components = {
                "base": parsed.get("base", ""),
                "level1_direction": parsed.get("level1_direction",
                    "What type of problem is this? Think about what category it falls into."),
                "level2_concept": parsed.get("level2_concept",
                    "What is the key concept or formula you need here?"),
                "level3_specific": parsed.get("level3_specific",
                    "Try starting with the first step. What do you get?"),
                "framework": parsed.get("framework", ""),
            }

            if not components["base"]:
                raise ValueError("Empty base component")

            return components, principle_map
        except Exception as e:
            tqdm.write(f"  Principle init error: {e}")
            return self._decompose_fallback(""), {}

    def _decompose_fallback(self, seed_prompt: str) -> dict[str, str]:
        """Fallback decomposition when principles aren't available."""
        return {
            "base": seed_prompt or "You are a math tutor. Guide students without revealing answers.",
            "level1_direction": "What type of problem is this? Think about what category it falls into.",
            "level2_concept": "What is the key concept or formula you need here?",
            "level3_specific": "Try starting with the first step. What do you get?",
            "framework": "",
        }

    # ── Phase 2: Component optimization (reused from hintgrad) ──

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

    def _get_relevant_principles(
        self, target: str, principles: str, principle_map: dict,
    ) -> str:
        """Extract principles relevant to the target component."""
        if not principles:
            return ""

        indices = principle_map.get(target, [])
        if not indices:
            # Return all principles if no map exists
            return principles[:500]

        # Extract numbered principles from the text
        lines = principles.split("\n")
        relevant = []
        for line in lines:
            for idx in indices:
                if line.strip().startswith(f"{idx}.") or line.strip().startswith(f"{idx})"):
                    relevant.append(line.strip())
                    break

        return "\n".join(relevant) if relevant else principles[:500]

    def _compute_component_gradient(
        self, target: str, components: dict[str, str], full_prompt: str,
        details: list[dict], avg_score: float, disc_analysis: str,
        focus: str, relevant_principles: str,
    ) -> str:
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
            messages=[{"role": "user", "content": PRINCIPLE_COMPONENT_GRADIENT_PROMPT.format(
                component_name=target,
                full_prompt=full_prompt[:600],
                component_text=components[target],
                eval_summary="\n".join(summary_lines),
                avg_score=avg_score,
                n_examples=len(details),
                disc_analysis=disc_analysis,
                focus=focus,
                relevant_principles=relevant_principles or "N/A",
                reward_context=self._get_reward_context(),
            )}],
            temperature=0.7, max_tokens=512, num_retries=3,
        )
        return response.choices[0].message.content.strip()

    def _apply_component_update(
        self, target: str, current_text: str, gradient: str,
        relevant_principles: str,
    ) -> str:
        spec = self.COMPONENT_SPECS.get(target, {"max_length": "2-3 sentences"})
        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{"role": "user", "content": PRINCIPLE_COMPONENT_UPDATE_PROMPT.format(
                    component_name=target,
                    component_text=current_text,
                    gradient=gradient,
                    max_length=spec["max_length"],
                    relevant_principles=relevant_principles or "N/A",
                )}],
                temperature=0.5, max_tokens=512, num_retries=3,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            return ""

    def _check_fidelity(
        self, target: str, component_text: str, relevant_principles: str,
    ) -> float:
        """Check principle fidelity of a component update."""
        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{"role": "user", "content": PRINCIPLE_FIDELITY_CHECK_PROMPT.format(
                    component_name=target,
                    component_text=component_text,
                    relevant_principles=relevant_principles,
                )}],
                temperature=0.1,
                max_tokens=256,
                num_retries=3,
            )
            parsed = self._parse_json(response.choices[0].message.content.strip())
            score = float(parsed.get("fidelity_score", 10.0))
            reason = parsed.get("reason", "")
            if reason:
                tqdm.write(f"  Fidelity check ({target}): {score:.1f} — {reason[:80]}")
            return score
        except Exception:
            # On error, assume fidelity is acceptable
            return 10.0

    # ── Evaluation ──

    def _evaluate_with_details(
        self, prompt: str, trainset: list[dict[str, Any]], batch_size: int,
        logger: OptimizationLogger | None = None, iteration: int = -1,
    ) -> tuple[float, list[dict[str, Any]]]:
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
                    iteration=iteration,
                    problem=r["problem"],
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
