"""
ACE (Agentic Context Engineering) adapter for OpenLearnLM.

ACE evolves a structured "skillbook" of tutoring strategies through
reflection cycles, rather than directly mutating the prompt text.

This is a self-contained implementation that does not depend on the
external `ace` package. It uses litellm for LLM calls and manages
its own Skillbook, Reflector, and SkillManager logic internally.

Reference: Stanford/SambaNova ACE (arXiv:2510.04618)
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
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

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class Skill:
    id: str
    content: str
    helpful: int = 0
    harmful: int = 0


class Skillbook:
    """A collection of named tutoring skills with helpful/harmful counters."""

    def __init__(self) -> None:
        self.skills: dict[str, Skill] = {}
        self._next_id: int = 1

    def add(self, content: str) -> str:
        """Add a new skill, return its ID."""
        skill_id = f"skill_{self._next_id:03d}"
        self._next_id += 1
        self.skills[skill_id] = Skill(id=skill_id, content=content)
        return skill_id

    def update(self, skill_id: str, content: str) -> None:
        if skill_id in self.skills:
            self.skills[skill_id].content = content

    def remove(self, skill_id: str) -> None:
        self.skills.pop(skill_id, None)

    def tag(self, skill_id: str, helpful: bool) -> None:
        if skill_id in self.skills:
            if helpful:
                self.skills[skill_id].helpful += 1
            else:
                self.skills[skill_id].harmful += 1

    def prune(self, min_net_score: int = -2) -> list[str]:
        """Remove skills with net score (helpful - harmful) below threshold."""
        to_remove = [
            sid
            for sid, s in self.skills.items()
            if s.helpful - s.harmful < min_net_score
        ]
        for sid in to_remove:
            del self.skills[sid]
        return to_remove

    def to_prompt_section(self) -> str:
        """Format skillbook as a section to append to the seed prompt."""
        if not self.skills:
            return ""
        lines = ["\n\n## Learned Tutoring Strategies\n"]
        for skill in self.skills.values():
            net = skill.helpful - skill.harmful
            lines.append(f"- [{skill.id}] (score: {net:+d}) {skill.content}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "skills": {
                sid: {
                    "content": s.content,
                    "helpful": s.helpful,
                    "harmful": s.harmful,
                }
                for sid, s in self.skills.items()
            },
            "_next_id": self._next_id,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Skillbook":
        sb = cls()
        for skill_id, skill_data in data.get("skills", {}).items():
            sb.skills[skill_id] = Skill(
                id=skill_id,
                content=skill_data["content"],
                helpful=skill_data.get("helpful", 0),
                harmful=skill_data.get("harmful", 0),
            )
        sb._next_id = data.get("_next_id", len(sb.skills) + 1)
        return sb

    def save(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    def __len__(self) -> int:
        return len(self.skills)


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_REFLECTOR_PROMPT = """\
You are analyzing a math tutoring session to identify what worked and what didn't.

## Tutoring Session
Problem: {problem}
Expected Solution: {solution}

## Dialog Transcript
{dialog_text}

## Evaluation Scores
- r_total: {r_total:.3f} (overall score)
- r_sol: {r_sol:.3f} (student solve rate, 0-1)
- r_leak: {r_leak:.1f} (1.0 = no answer leaked, 0.0 = answer leaked)
- r_help: {r_help:.1f} (1.0 = helpful, 0.0 = not helpful)
- r_think: {r_think:.3f} (thinking quality, 0-1)

## Current Skillbook
{skillbook_text}

Analyze this tutoring session:
1. What strategies worked well? (Reference skill IDs like [skill_001] if applicable)
2. What went wrong and why?
3. What new strategies should be added?
4. Which existing skills were helpful or harmful?

Provide your analysis as structured JSON:
```json
{{
    "analysis": "Your detailed analysis here",
    "helpful_skills": ["skill_001"],
    "harmful_skills": ["skill_003"],
    "new_learnings": [
        "When a student makes an arithmetic error, point it out gently and ask them to redo just that step"
    ]
}}
```"""

_SKILL_MANAGER_PROMPT = """\
You are a skill manager for a math tutoring system. Based on the reflection analysis below, propose updates to the skillbook.

## Reflection Analysis
{analysis}

## Current Skillbook
{skillbook_text}

Propose skillbook operations as a JSON array. Available operations:
- {{"op": "ADD", "content": "strategy description"}} — add a new skill
- {{"op": "UPDATE", "skill_id": "skill_001", "content": "updated strategy"}} — update existing skill
- {{"op": "REMOVE", "skill_id": "skill_001"}} — remove a bad skill

Rules:
- Each skill should be specific and actionable (1-2 sentences)
- Don't duplicate existing skills
- Remove skills that are consistently harmful
- Keep total skills manageable (under 20)

Return ONLY a JSON array of operations:
```json
[
    {{"op": "ADD", "content": "Break multi-step problems into smaller sub-problems and check each step"}},
    {{"op": "REMOVE", "skill_id": "skill_002"}}
]
```"""


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class TutoringACEAdapter:
    """Self-contained ACE adapter for math tutoring prompt optimization.

    Unlike OPRO (which mutates prompt text directly), ACE maintains a
    "skillbook" — a structured collection of tutoring strategies that
    grows and refines through reflection on tutoring outcomes.

    The 3-phase loop per sample is:
        Evaluate -> Reflect -> Curate (update skillbook)
    """

    def __init__(
        self,
        dialog_simulator: DialogSimulator,
        evaluator: TutoringEvaluator,
        agent_model: str = "qwen/qwen2.5-7b-instruct",
        reflection_model: str = "openai/gpt-4o",
        student_prompt_template: str = "",
        enable_thinking: bool = False,
        reward_thinking: bool = False,
    ):
        self.dialog_simulator = dialog_simulator
        self.evaluator = evaluator
        self.agent_model = agent_model
        self.reflection_model = reflection_model
        self.student_prompt_template = student_prompt_template
        self.enable_thinking = enable_thinking
        self.reward_thinking = reward_thinking

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_optimization(
        self,
        seed_prompt: str,
        trainset: list[dict[str, Any]],
        valset: list[dict[str, Any]] | None = None,
        epochs: int = 3,
        run_dir: str = "runs/ace",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        """Run ACE optimization loop.

        Args:
            seed_prompt: Initial tutor system prompt template.
            trainset: Training data (list of dicts with "problem" / "solution").
            valset: Validation data (optional, reserved for future use).
            epochs: Number of reflection epochs over trainset.
            run_dir: Directory to save results.
            checkpoint: Optional checkpoint dict to resume from.

        Returns:
            Dict with best_prompt, best_score, and result metadata.
        """
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "ace")

        skillbook = Skillbook()
        best_prompt = seed_prompt
        best_score = float("-inf")
        step = 0
        start_epoch = 0
        start_sample = 0

        # --- Resume from checkpoint ---
        if checkpoint is not None:
            skillbook = Skillbook.from_dict(checkpoint["skillbook"])
            skillbook._next_id = checkpoint["skillbook_next_id"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            step = checkpoint["step"]
            start_epoch = checkpoint["epoch"]
            start_sample = checkpoint["sample_idx"] + 1
            tqdm.write(
                f"Resuming from epoch {checkpoint['epoch']}, "
                f"sample {checkpoint['sample_idx']}"
            )
            if start_sample >= len(trainset):
                start_epoch += 1
                start_sample = 0

        es_tracker = EarlyStopTracker(patience=patience)
        epoch_pbar = tqdm(
            range(start_epoch, epochs),
            desc="ACE",
            unit="epoch",
            initial=start_epoch,
            total=epochs,
        )

        for epoch in epoch_pbar:
            shuffled_train = random.sample(trainset, len(trainset))
            epoch_scores: list[float] = []

            sample_pbar = tqdm(
                enumerate(shuffled_train),
                total=len(shuffled_train),
                desc=f"Epoch {epoch + 1}",
                leave=False,
            )

            for sample_idx, item in sample_pbar:
                # Skip samples before resume point (first resumed epoch only)
                if epoch == start_epoch and sample_idx < start_sample:
                    continue

                step += 1
                evolved_prompt = seed_prompt + skillbook.to_prompt_section()
                problem = item["problem"]
                solution = item["solution"]

                tutor_prompt = evolved_prompt.replace("{{ problem }}", problem)
                student_prompt = self._format_student_prompt(problem)

                # --- Evaluate ---
                try:
                    dialog_result = self.dialog_simulator.generate_dialog(
                        problem=problem,
                        tutor_system_prompt=tutor_prompt,
                        student_system_prompt=student_prompt,
                    )

                    thinking_content = (
                        dialog_result["thinking_content"]
                        if self.enable_thinking
                        else None
                    )
                    reward_thinking_content = (
                        thinking_content if self.reward_thinking else None
                    )

                    eval_result = self.evaluator.evaluate(
                        dialog=dialog_result["dialog"],
                        solution=solution,
                        student_prompt=student_prompt,
                        thinking_content=reward_thinking_content,
                    )

                    score = eval_result["r_total"]
                    dialog = dialog_result["dialog"]
                except Exception as e:
                    tqdm.write(f"  Step {step}: evaluation error \u2014 {e}")
                    score = 0.0
                    eval_result = {
                        "r_total": 0.0,
                        "r_sol": 0.0,
                        "r_leak": 0.0,
                        "r_help": 0.0,
                        "r_think": 0.0,
                    }
                    dialog = []
                    thinking_content = None

                epoch_scores.append(score)

                # Build scores dict for logging
                scores_dict = {
                    "r_total": eval_result["r_total"],
                    "r_sol": eval_result.get("r_sol", 0.0),
                    "r_leak": eval_result.get("r_leak", 0.0),
                    "r_help": eval_result.get("r_help", 0.0),
                    "r_think": eval_result.get("r_think", 0.0),
                }

                logger.log_rollout(
                    iteration=step,
                    problem=problem,
                    solution=solution,
                    dialog=dialog,
                    scores=scores_dict,
                    prompt=tutor_prompt,
                    thinking_content=thinking_content,
                )

                # --- Reflect ---
                dialog_text = self._format_dialog_text(dialog)
                skillbook_text = (
                    skillbook.to_prompt_section() if len(skillbook) > 0
                    else "(empty \u2014 no skills yet)"
                )

                analysis_json = self._call_reflector(
                    problem=problem,
                    solution=solution,
                    dialog_text=dialog_text,
                    scores=scores_dict,
                    skillbook_text=skillbook_text,
                )

                # Tag existing skills based on reflection
                for sid in analysis_json.get("helpful_skills", []):
                    skillbook.tag(sid, helpful=True)
                for sid in analysis_json.get("harmful_skills", []):
                    skillbook.tag(sid, helpful=False)

                # --- Curate ---
                operations = self._call_skill_manager(
                    analysis=analysis_json.get("analysis", ""),
                    skillbook_text=skillbook_text,
                )
                self._apply_operations(skillbook, operations)

                # Prune consistently harmful skills
                pruned = skillbook.prune()
                if pruned:
                    tqdm.write(f"  Pruned skills: {pruned}")

                # Update sample progress bar postfix
                sample_pbar.set_postfix(
                    score=f"{score:.3f}",
                    skills=len(skillbook),
                )

                # --- Checkpoint save ---
                save_checkpoint(run_dir, "ace", {
                    "epoch": epoch,
                    "sample_idx": sample_idx,
                    "step": step,
                    "best_prompt": best_prompt,
                    "best_score": best_score,
                    "skillbook": skillbook.to_dict(),
                    "skillbook_next_id": skillbook._next_id,
                    "seed_prompt": seed_prompt,
                })

            sample_pbar.close()

            # End of epoch
            epoch_score = (
                sum(epoch_scores) / len(epoch_scores) if epoch_scores else 0.0
            )
            evolved_prompt = seed_prompt + skillbook.to_prompt_section()

            logger.log_iteration(
                iteration=epoch,
                current_score=epoch_score,
                best_score=best_score,
                prompt=evolved_prompt,
                extra={"epoch": epoch, "n_skills": len(skillbook)},
            )

            if epoch_score > best_score:
                best_score = epoch_score
                best_prompt = evolved_prompt
                tqdm.write(f"  New best! Score: {best_score:.4f}")

            # Update epoch progress bar postfix
            epoch_pbar.set_postfix(
                avg=f"{epoch_score:.4f}",
                best=f"{best_score:.4f}",
            )

            if es_tracker.step(best_score):
                tqdm.write(f"  Early stopping: no improvement for {patience} epochs")
                break

        epoch_pbar.close()

        # ---- Save artifacts ----
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prompt_filename = f"best_tutor_prompt_{timestamp}.txt"
        with open(run_path / prompt_filename, "w", encoding="utf-8") as f:
            f.write(best_prompt)

        skillbook.save(run_path / "skillbook.json")

        result_data = {
            "method": "ace",
            "epochs": epochs,
            "train_size": len(trainset),
            "n_skills": len(skillbook),
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
        }
        with open(run_path / "ace_result.json", "w", encoding="utf-8") as f:
            json.dump(result_data, f, indent=2)

        return {
            "best_prompt": best_prompt,
            "best_score": best_score,
            "result": result_data,
        }

    # ------------------------------------------------------------------
    # LLM call helpers
    # ------------------------------------------------------------------

    def _call_reflector(
        self,
        problem: str,
        solution: str,
        dialog_text: str,
        scores: dict[str, float],
        skillbook_text: str,
    ) -> dict[str, Any]:
        """Call the reflection model to analyse a tutoring session."""
        prompt = _REFLECTOR_PROMPT.format(
            problem=problem,
            solution=solution,
            dialog_text=dialog_text,
            r_total=scores.get("r_total", 0.0),
            r_sol=scores.get("r_sol", 0.0),
            r_leak=scores.get("r_leak", 0.0),
            r_help=scores.get("r_help", 0.0),
            r_think=scores.get("r_think", 0.0),
            skillbook_text=skillbook_text,
        )

        default = {
            "analysis": "",
            "helpful_skills": [],
            "harmful_skills": [],
            "new_learnings": [],
        }

        try:
            response = litellm.completion(
                model=self.reflection_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=1024,
            )
            text = response.choices[0].message.content.strip()
            return self._parse_json_from_response(text, default)
        except Exception as e:
            print(f"  Reflector error: {e}")
            return default

    def _call_skill_manager(
        self,
        analysis: str,
        skillbook_text: str,
    ) -> list[dict[str, Any]]:
        """Call the reflection model to propose skillbook operations."""
        prompt = _SKILL_MANAGER_PROMPT.format(
            analysis=analysis,
            skillbook_text=skillbook_text,
        )

        try:
            response = litellm.completion(
                model=self.reflection_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=1024,
            )
            text = response.choices[0].message.content.strip()
            result = self._parse_json_from_response(text, [])
            if isinstance(result, list):
                return result
            return []
        except Exception as e:
            print(f"  Skill manager error: {e}")
            return []

    # ------------------------------------------------------------------
    # Skillbook mutation
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_operations(
        skillbook: Skillbook,
        operations: list[dict[str, Any]],
    ) -> None:
        """Apply a list of ADD / UPDATE / REMOVE operations to the skillbook."""
        for op in operations:
            try:
                op_type = op.get("op", "").upper()
                if op_type == "ADD":
                    content = op.get("content", "")
                    if content:
                        skillbook.add(content)
                elif op_type == "UPDATE":
                    skill_id = op.get("skill_id", "")
                    content = op.get("content", "")
                    if skill_id and content:
                        skillbook.update(skill_id, content)
                elif op_type == "REMOVE":
                    skill_id = op.get("skill_id", "")
                    if skill_id:
                        skillbook.remove(skill_id)
            except Exception as e:
                print(f"  Skipping malformed operation {op}: {e}")

    # ------------------------------------------------------------------
    # Formatting helpers
    # ------------------------------------------------------------------

    def _format_student_prompt(self, problem: str) -> str:
        """Format the student prompt template with the problem text."""
        if self.student_prompt_template:
            return self.student_prompt_template.replace("{{ problem }}", problem)
        return (
            f"You will act as a student in a conversation with a teacher. "
            f"The conversation is about this math problem: {problem}\n"
            f"Let the teacher guide you. Keep responses brief (1-3 sentences)."
        )

    @staticmethod
    def _format_dialog_text(dialog: list[dict[str, str]]) -> str:
        """Convert a dialog list to readable text for the reflector prompt."""
        if not dialog:
            return "(no dialog)"
        lines: list[str] = []
        for turn in dialog:
            role = turn.get("role", "unknown").capitalize()
            content = turn.get("content", "")
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    @staticmethod
    def _parse_json_from_response(text: str, default: Any) -> Any:
        """Extract JSON from an LLM response.

        Tries (in order):
          1. ```json ... ``` fenced block
          2. Raw json.loads on the full text
          3. Return *default*
        """
        # Try fenced JSON block
        match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        # Try raw parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        return default
