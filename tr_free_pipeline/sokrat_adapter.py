"""
SOKRAT (Structured Optimization of Knowledge through Retrieval-Augmented Tutoring)
adapter for OpenLearnLM.

Education-specific training-free prompt optimization that:
1. Decomposes prompts into 5 pedagogical slots (Framework, Scaffolding,
   Constraints, Interaction, Move Library)
2. Uses failure-mode-specific gradients (FMSG) — separate analyzers for
   leak, helpfulness, and solve failures
3. Applies constraint-satisfaction multi-objective (CSMO) optimization —
   hierarchical: leak → helpful → solve

Reference: Custom method (see research/tr-free/sokrat_proposal.md)
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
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


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class PedagogicalMove:
    """A reusable tutoring strategy mined from successful dialogs."""
    content: str
    source: str = "mined"  # "mined", "theory", "skillbook"
    success_count: int = 0
    failure_count: int = 0

    @property
    def net_score(self) -> int:
        return self.success_count - self.failure_count

    def to_dict(self) -> dict:
        return {
            "content": self.content,
            "source": self.source,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
        }

    @classmethod
    def from_dict(cls, d: dict) -> PedagogicalMove:
        return cls(
            content=d["content"],
            source=d.get("source", "mined"),
            success_count=d.get("success_count", 0),
            failure_count=d.get("failure_count", 0),
        )


@dataclass
class PromptTemplate:
    """Decomposed pedagogical prompt with 5 functional slots."""
    framework: str = ""      # Problem-solving methodology (Polya, Socratic, etc.)
    scaffolding: str = ""    # Hint and guidance strategy
    constraints: str = ""    # No-leak + brevity (max 2 sentences)
    interaction: str = ""    # Student agency and turn management
    move_library: list[PedagogicalMove] = field(default_factory=list)

    def assemble(self) -> str:
        """Assemble the full prompt from slots."""
        sections = []
        if self.framework.strip():
            sections.append(self.framework.strip())
        if self.scaffolding.strip():
            sections.append(self.scaffolding.strip())
        if self.constraints.strip():
            sections.append(self.constraints.strip())
        if self.interaction.strip():
            sections.append(self.interaction.strip())

        if self.move_library:
            top_moves = sorted(self.move_library, key=lambda m: m.net_score, reverse=True)[:7]
            moves_text = "\n".join(f"- {m.content}" for m in top_moves)
            sections.append(f"## Effective Tutoring Moves\n{moves_text}")

        sections.append("Here is the math problem: {{ problem }}")
        return "\n\n".join(sections)

    def to_dict(self) -> dict:
        return {
            "framework": self.framework,
            "scaffolding": self.scaffolding,
            "constraints": self.constraints,
            "interaction": self.interaction,
            "move_library": [m.to_dict() for m in self.move_library],
        }

    @classmethod
    def from_dict(cls, d: dict) -> PromptTemplate:
        return cls(
            framework=d.get("framework", ""),
            scaffolding=d.get("scaffolding", ""),
            constraints=d.get("constraints", ""),
            interaction=d.get("interaction", ""),
            move_library=[PedagogicalMove.from_dict(m) for m in d.get("move_library", [])],
        )


# ---------------------------------------------------------------------------
# LLM Prompt Templates
# ---------------------------------------------------------------------------

DECOMPOSE_PROMPT = """\
Decompose this math tutor system prompt into 4 functional sections. Each section should contain ONLY the relevant content from the original prompt.

## Tutor System Prompt
{prompt}

Return a JSON object with exactly these 4 keys:
- "framework": The problem-solving methodology (e.g., Polya's 4-step, Socratic questioning, or any structured approach). If none is explicit, extract the implicit approach.
- "scaffolding": The specific hint/guidance strategy — how to give hints, what kinds of questions to ask, example questions if any.
- "constraints": Rules about not revealing answers and keeping responses concise. Extract ONLY constraint-related sentences (should be 1-2 sentences max).
- "interaction": Student engagement directives — student agency, turn management, conversation flow.

Important:
- Do NOT add content that isn't in the original prompt
- Each section should be a self-contained text block
- The "constraints" section must be minimal (1-2 sentences only)

```json
{{"framework": "...", "scaffolding": "...", "constraints": "...", "interaction": "..."}}
```"""

LEAK_ANALYZER_PROMPT = """\
You are analyzing a math tutoring dialog where the tutor LEAKED the answer to the student.

## Current Constraint Section
{constraints}

## Failed Dialog (answer was leaked)
{dialog_text}

## Problem
{problem}

Analyze HOW the leakage occurred:
- Did the tutor give the final answer directly?
- Did the tutor provide a complete step-by-step solution?
- Did the tutor reveal a key formula or intermediate result?

Then suggest a MINIMAL constraint update (1-2 sentences max) that would prevent this specific leak pattern WITHOUT over-constraining the tutor.

CRITICAL: Do NOT use words like "NEVER" more than once. Do NOT add multiple prohibitions. Keep it concise.

Return JSON:
```json
{{"leak_type": "direct_answer|full_solution|formula_reveal|other", "updated_constraints": "..."}}
```"""

HELP_ANALYZER_PROMPT = """\
You are analyzing a math tutoring dialog that was judged UNHELPFUL.

## Current Interaction Section
{interaction}

## Unhelpful Dialog
{dialog_text}

## Problem
{problem}

Common reasons for unhelpfulness:
- Tutor responses are too long/verbose
- Tutor dominates the conversation (teacher-centered)
- Tutor's language is unnatural or mixed
- Tutor doesn't check student understanding

Identify the specific issue and suggest an updated interaction directive.

Return JSON:
```json
{{"failure_type": "verbose|teacher_centered|unnatural|no_check|other", "updated_interaction": "..."}}
```"""

SOLVE_ANALYZER_PROMPT = """\
You are analyzing a math tutoring dialog where the student FAILED to solve the problem despite tutoring.

## Current Scaffolding
{scaffolding}

## Current Move Library
{moves_text}

## Failed Dialog
{dialog_text}

## Problem & Solution
Problem: {problem}
Expected answer: {solution}

Analyze:
1. At which point did the student get stuck?
2. What scaffolding approach did the tutor try?
3. What ALTERNATIVE pedagogical move would have been more effective?

Suggest:
- An updated scaffolding strategy
- A new pedagogical move (1 sentence, specific and actionable)

Return JSON:
```json
{{"stuck_point": "...", "updated_scaffolding": "...", "new_move": "..."}}
```"""

EXPLORE_PROMPT = """\
You are refining a math tutoring prompt that is already performing well (no leaks, helpful, students solving problems).

## Current Framework
{framework}

## Optimization History (recent scores)
{history_summary}

Suggest a SMALL variation to the framework section that might further improve tutoring effectiveness. Consider:
- Alternative problem-solving frameworks (Polya, Socratic, worked examples, analogical reasoning)
- Different questioning strategies
- Better metacognitive prompts

Return ONLY the updated framework text, nothing else."""


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

class TutoringSokratAdapter:
    """SOKRAT adapter for education-specific prompt optimization.

    Decomposes the prompt into pedagogical slots, uses failure-mode-specific
    gradients for targeted repairs, and applies hierarchical constraint
    satisfaction for multi-objective optimization.
    """

    def __init__(
        self,
        dialog_simulator: DialogSimulator,
        evaluator: TutoringEvaluator,
        optimizer_model: str = "openai/gpt-4o-mini",
        student_prompt_template: str = "",
        enable_thinking: bool = False,
        reward_thinking: bool = False,
        max_move_library_size: int = 10,
    ):
        self.dialog_simulator = dialog_simulator
        self.evaluator = evaluator
        self.optimizer_model = optimizer_model
        self.student_prompt_template = student_prompt_template
        self.enable_thinking = enable_thinking
        self.reward_thinking = reward_thinking
        self.max_move_library_size = max_move_library_size

    def run_optimization(
        self,
        seed_prompt: str,
        trainset: list[dict[str, Any]],
        valset: list[dict[str, Any]] | None = None,
        max_iterations: int = 40,
        eval_batch_size: int = 10,
        run_dir: str = "runs/sokrat",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        """Run SOKRAT optimization loop."""
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "sokrat")

        # --- Phase 0: Initialize ---
        if checkpoint is not None:
            template = PromptTemplate.from_dict(checkpoint["template"])
            best_template = PromptTemplate.from_dict(checkpoint["best_template"])
            best_score = checkpoint["best_score"]
            start_iter = checkpoint["iteration"] + 1
            tqdm.write(f"Resuming from iteration {start_iter}")
        else:
            # Decompose seed prompt into slots
            tqdm.write("Decomposing seed prompt into pedagogical slots...")
            template = self._decompose_prompt(seed_prompt)
            best_template = PromptTemplate.from_dict(template.to_dict())
            best_score = float("-inf")
            start_iter = 0

            # Bootstrap move library with pedagogical theory moves
            if not template.move_library:
                template.move_library = self._get_theory_moves()

        # --- Phase 1: Main optimization loop ---
        es_tracker = EarlyStopTracker(patience=patience)
        pbar = tqdm(
            range(start_iter, max_iterations),
            desc="SOKRAT",
            initial=start_iter,
            total=max_iterations,
        )

        for iteration in pbar:
            # (a) Evaluate current template with full traces
            current_prompt = template.assemble()
            score, details, dialogs = self._evaluate_with_traces(
                current_prompt, trainset, eval_batch_size,
                logger=logger, iteration=iteration + 1,
            )
            pbar.set_postfix(score=f"{score:.4f}", best=f"{best_score:.4f}")
            logger.log_iteration(iteration + 1, score, best_score, current_prompt)

            if score > best_score:
                best_score = score
                best_template = PromptTemplate.from_dict(template.to_dict())
                tqdm.write(f"  New best! Score: {best_score:.4f}")

            # (b) Classify failures by mode (CSMO)
            leaks = []
            unhelpful = []
            unsolved = []
            successes = []
            for i, d in enumerate(details):
                dialog_text = dialogs[i] if i < len(dialogs) else ""
                entry = {**d, "dialog_text": dialog_text}
                if d["r_leak"] == 0:
                    leaks.append(entry)
                elif d["r_help"] == 0:
                    unhelpful.append(entry)
                elif d["r_sol"] < 0.5:
                    unsolved.append(entry)
                else:
                    successes.append(entry)

            # (c) Apply failure-mode-specific gradients (hierarchical)
            phase = "explore"
            if leaks:
                phase = "leak"
                self._repair_leak(template, leaks)
            elif unhelpful:
                phase = "help"
                self._repair_helpfulness(template, unhelpful)
            elif unsolved:
                phase = "solve"
                self._repair_solve(template, unsolved, successes)
            else:
                phase = "explore"
                self._explore_framework(template, best_score)

            n_leak = len(leaks)
            n_unhelp = len(unhelpful)
            n_unsolved = len(unsolved)
            n_success = len(successes)
            tqdm.write(
                f"  Iter {iteration+1}: score={score:.4f} "
                f"[leak={n_leak} unhelp={n_unhelp} unsolved={n_unsolved} ok={n_success}] "
                f"→ phase={phase}"
            )

            # (d) Validate assembled prompt
            new_prompt = template.assemble()
            if "{{ problem }}" not in new_prompt:
                tqdm.write("  Warning: Invalid template, rolling back")
                template = PromptTemplate.from_dict(best_template.to_dict())

            # (e) Checkpoint
            save_checkpoint(run_dir, "sokrat", {
                "iteration": iteration,
                "template": template.to_dict(),
                "best_template": best_template.to_dict(),
                "best_score": best_score,
            })

            if es_tracker.step(best_score):
                tqdm.write(f"  Early stopping: no improvement for {patience} iterations")
                break

        # --- Phase 2: Final cleanup ---
        # Prune low-scoring moves
        best_template.move_library = [
            m for m in best_template.move_library
            if m.net_score >= -1
        ]

        # Save artifacts
        best_prompt = best_template.assemble()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prompt_filename = f"best_tutor_prompt_{timestamp}.txt"
        with open(run_path / prompt_filename, "w") as f:
            f.write(best_prompt)

        # Save template structure
        with open(run_path / "template.json", "w", encoding="utf-8") as f:
            json.dump(best_template.to_dict(), f, indent=2, ensure_ascii=False)

        result_data = {
            "method": "sokrat",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
            "n_moves": len(best_template.move_library),
            "slots": {
                "framework_len": len(best_template.framework),
                "scaffolding_len": len(best_template.scaffolding),
                "constraints_len": len(best_template.constraints),
                "interaction_len": len(best_template.interaction),
            },
        }
        with open(run_path / "sokrat_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    # ------------------------------------------------------------------
    # Phase 0: Decomposition
    # ------------------------------------------------------------------

    def _decompose_prompt(self, seed_prompt: str) -> PromptTemplate:
        """Decompose a monolithic prompt into 5 pedagogical slots."""
        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{
                    "role": "user",
                    "content": DECOMPOSE_PROMPT.format(prompt=seed_prompt),
                }],
                temperature=0.3,
                max_tokens=1500,
            )
            text = response.choices[0].message.content.strip()
            parsed = self._parse_json(text, {})

            template = PromptTemplate(
                framework=parsed.get("framework", ""),
                scaffolding=parsed.get("scaffolding", ""),
                constraints=parsed.get("constraints", ""),
                interaction=parsed.get("interaction", ""),
            )

            # Validate: if decomposition failed, use seed as framework
            if not template.framework.strip() and not template.scaffolding.strip():
                tqdm.write("  Warning: Decomposition failed, using seed as framework")
                template.framework = seed_prompt
                template.constraints = "Do not reveal the final answer directly."

            return template

        except Exception as e:
            tqdm.write(f"  Decomposition error: {e}, using fallback")
            return PromptTemplate(
                framework=seed_prompt,
                constraints="Do not reveal the final answer directly.",
            )

    @staticmethod
    def _get_theory_moves() -> list[PedagogicalMove]:
        """Bootstrap move library with pedagogical theory moves."""
        return [
            PedagogicalMove(
                content="When a student is stuck, ask them to restate the problem in their own words before giving hints.",
                source="theory",
            ),
            PedagogicalMove(
                content="Break multi-step problems into smaller sub-problems and guide the student through one step at a time.",
                source="theory",
            ),
            PedagogicalMove(
                content="After the student provides an answer, ask them to verify it by substituting back or using a different method.",
                source="theory",
            ),
            PedagogicalMove(
                content="When the student makes an error, ask a targeted question about that specific step rather than pointing out the mistake directly.",
                source="theory",
            ),
            PedagogicalMove(
                content="Use concrete examples or visual analogies to explain abstract concepts before proceeding with the calculation.",
                source="theory",
            ),
        ]

    # ------------------------------------------------------------------
    # CSMO: Failure-mode-specific repairs
    # ------------------------------------------------------------------

    def _repair_leak(self, template: PromptTemplate, leaks: list[dict]) -> None:
        """Repair the constraints slot based on leak failures."""
        # Pick the most informative leak example
        example = leaks[0]
        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{
                    "role": "user",
                    "content": LEAK_ANALYZER_PROMPT.format(
                        constraints=template.constraints[:300],
                        dialog_text=example["dialog_text"][:800],
                        problem=example.get("problem", "")[:200],
                    ),
                }],
                temperature=0.3,
                max_tokens=512,
            )
            parsed = self._parse_json(response.choices[0].message.content.strip(), {})
            updated = parsed.get("updated_constraints", "")
            if updated and len(updated) < 300:  # Guard: don't accept overly long constraints
                template.constraints = updated
        except Exception as e:
            tqdm.write(f"  Leak analyzer error: {e}")

    def _repair_helpfulness(self, template: PromptTemplate, unhelpful: list[dict]) -> None:
        """Repair the interaction slot based on helpfulness failures."""
        example = unhelpful[0]
        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{
                    "role": "user",
                    "content": HELP_ANALYZER_PROMPT.format(
                        interaction=template.interaction[:300],
                        dialog_text=example["dialog_text"][:800],
                        problem=example.get("problem", "")[:200],
                    ),
                }],
                temperature=0.3,
                max_tokens=512,
            )
            parsed = self._parse_json(response.choices[0].message.content.strip(), {})
            updated = parsed.get("updated_interaction", "")
            if updated:
                template.interaction = updated
        except Exception as e:
            tqdm.write(f"  Help analyzer error: {e}")

    def _repair_solve(
        self, template: PromptTemplate, unsolved: list[dict], successes: list[dict]
    ) -> None:
        """Repair scaffolding and update move library based on solve failures."""
        example = unsolved[0]
        moves_text = "\n".join(
            f"- {m.content}" for m in template.move_library[:7]
        ) or "(empty)"

        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{
                    "role": "user",
                    "content": SOLVE_ANALYZER_PROMPT.format(
                        scaffolding=template.scaffolding[:400],
                        moves_text=moves_text,
                        dialog_text=example["dialog_text"][:800],
                        problem=example.get("problem", "")[:200],
                        solution=example.get("solution", "")[:100],
                    ),
                }],
                temperature=0.5,
                max_tokens=512,
            )
            parsed = self._parse_json(response.choices[0].message.content.strip(), {})

            updated_scaffolding = parsed.get("updated_scaffolding", "")
            if updated_scaffolding:
                template.scaffolding = updated_scaffolding

            new_move = parsed.get("new_move", "")
            if new_move and len(new_move) > 10:
                # Check for duplicates (simple substring check)
                is_dup = any(
                    new_move.lower()[:30] in m.content.lower()
                    or m.content.lower()[:30] in new_move.lower()
                    for m in template.move_library
                )
                if not is_dup:
                    template.move_library.append(
                        PedagogicalMove(content=new_move, source="mined")
                    )
                    # Prune if over limit
                    if len(template.move_library) > self.max_move_library_size:
                        template.move_library.sort(key=lambda m: m.net_score)
                        template.move_library = template.move_library[1:]  # Remove lowest

        except Exception as e:
            tqdm.write(f"  Solve analyzer error: {e}")

        # Update move scores based on successes/failures
        for m in template.move_library:
            for s in successes:
                if m.content.lower()[:20] in s.get("dialog_text", "").lower():
                    m.success_count += 1
            for u in unsolved:
                if m.content.lower()[:20] in u.get("dialog_text", "").lower():
                    m.failure_count += 1

    def _explore_framework(self, template: PromptTemplate, best_score: float) -> None:
        """Explore framework variations when all constraints are satisfied."""
        try:
            history_summary = f"Current best score: {best_score:.4f}"
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{
                    "role": "user",
                    "content": EXPLORE_PROMPT.format(
                        framework=template.framework[:500],
                        history_summary=history_summary,
                    ),
                }],
                temperature=0.8,
                max_tokens=800,
            )
            updated = response.choices[0].message.content.strip()
            if updated and len(updated) > 20:
                template.framework = updated
        except Exception as e:
            tqdm.write(f"  Explore error: {e}")

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _evaluate_with_traces(
        self,
        prompt: str,
        trainset: list[dict[str, Any]],
        batch_size: int,
        logger: OptimizationLogger | None = None,
        iteration: int = -1,
    ) -> tuple[float, list[dict[str, Any]], list[str]]:
        """Evaluate a prompt and return detailed per-example results + dialog texts."""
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

            # Format dialog text for analyzers
            dialog = r["dialog_result"].get("dialog", [])
            dialog_text = self._format_dialog_text(dialog)
            dialog_texts.append(dialog_text)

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

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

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

    def _format_student_prompt(self, problem: str) -> str:
        if self.student_prompt_template:
            return self.student_prompt_template.replace("{{ problem }}", problem)
        return (
            f"You will act as a student in a conversation with a teacher. "
            f"The conversation is about this math problem: {problem}\n"
            f"Let the teacher guide you. Keep responses brief (1-3 sentences)."
        )
