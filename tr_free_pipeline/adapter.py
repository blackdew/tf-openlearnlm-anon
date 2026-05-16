"""
TutoringGEPAAdapter -- connects the math tutoring system to the GEPA-style
optimization loop, with all optimization logic internalized.

The adapter:
1. evaluate(): Runs candidate tutor prompt on a batch of math problems via
   dialog simulation, computes reward scores, and optionally captures traces.
2. make_reflective_dataset(): Converts failed/low-scoring examples into
   structured feedback for the reflection LM to propose improved prompts.
3. run_optimization(): Self-contained GEPA optimization loop using Pareto-front
   selection, epoch-shuffled minibatching, and LLM-based instruction proposal.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import litellm
from tqdm import tqdm

from tr_free_pipeline.checkpoint import save_checkpoint
from tr_free_pipeline.data_loader import DataInst
from tr_free_pipeline.dialog_simulator import DialogSimulator
from tr_free_pipeline.early_stopping import EarlyStopTracker
from tr_free_pipeline.parallel_eval import evaluate_batch_parallel
from tr_free_pipeline.evaluator import TutoringEvaluator
from tr_free_pipeline.logger import OptimizationLogger

# Type aliases
Trajectory = dict[str, Any]  # Full trace of a single example
RolloutOutput = dict[str, Any]  # Summary output per example


# ---------------------------------------------------------------------------
# Local dataclasses (replaces gepa.core.adapter.EvaluationBatch)
# ---------------------------------------------------------------------------

@dataclass
class EvaluationBatch:
    """Container for the result of evaluating a candidate on a batch of data."""
    outputs: list[dict[str, Any]]
    scores: list[float]
    trajectories: list[dict[str, Any]] | None = None
    objective_scores: list[dict[str, float]] | None = None


@dataclass
class _GEPAState:
    """Mutable state tracked across GEPA optimization iterations."""
    candidates: list[dict[str, str]]
    val_scores: list[float]                          # aggregate val score per candidate
    val_subscores: list[dict[int, float]]             # per-val-instance scores per candidate
    objective_scores: list[dict[str, float]]          # per-candidate aggregate per-objective
    pareto_front: dict[int, float] = field(default_factory=dict)       # val_id -> best score
    pareto_programs: dict[int, set[int]] = field(default_factory=dict) # val_id -> candidate indices at front
    obj_pareto_front: dict[str, float] = field(default_factory=dict)   # objective name -> best score
    obj_pareto_programs: dict[str, set[int]] = field(default_factory=dict)  # objective -> candidate indices
    parents: list[int] = field(default_factory=list)
    total_evals: int = 0
    iteration: int = 0


# ---------------------------------------------------------------------------
# Default reflection prompt template
# (ported verbatim from gepa InstructionProposalSignature.default_prompt_template)
# ---------------------------------------------------------------------------

DEFAULT_REFLECTION_TEMPLATE = """I provided an assistant with the following instructions to perform a task for me:
```
<curr_param>
```

The following are examples of different task inputs provided to the assistant along with the assistant's response for each of them, and some feedback on how the assistant's response could be better:
```
<side_info>
```

Your task is to write a new instruction for the assistant.

Read the inputs carefully and identify the input format and infer detailed task description about the task I wish to solve with the assistant.

Read all the assistant responses and the corresponding feedback. Identify all niche and domain specific factual information about the task and include it in the instruction, as a lot of it may not be available to the assistant in the future. The assistant may have utilized a generalizable strategy to solve the task, if so, include that in the instruction as well.

Provide the new instructions within ``` blocks."""


# ---------------------------------------------------------------------------
# Pareto front utilities (ported verbatim from gepa/gepa_utils.py)
# ---------------------------------------------------------------------------

def _is_dominated(y: int, programs: set[int], pareto_front_mapping: dict[Any, set[int]]) -> bool:
    """Check whether candidate *y* is dominated by *programs* across all fronts it appears in."""
    y_fronts = [front for front in pareto_front_mapping.values() if y in front]
    for front in y_fronts:
        found_dominator_in_front = False
        for other_prog in front:
            if other_prog in programs:
                found_dominator_in_front = True
                break
        if not found_dominator_in_front:
            return False
    return True


def _remove_dominated_programs(
    pareto_front_mapping: dict[Any, set[int]],
    scores: dict[int, float] | None = None,
) -> dict[Any, set[int]]:
    """Remove dominated programs from all Pareto fronts, return cleaned mapping."""
    freq: dict[int, int] = {}
    for front in pareto_front_mapping.values():
        for p in front:
            freq[p] = freq.get(p, 0) + 1

    dominated: set[int] = set()
    programs = list(freq.keys())

    if scores is None:
        scores = dict.fromkeys(programs, 1)

    programs = sorted(programs, key=lambda x: scores[x], reverse=False)

    found_to_remove = True
    while found_to_remove:
        found_to_remove = False
        for y in programs:
            if y in dominated:
                continue
            if _is_dominated(y, set(programs).difference({y}).difference(dominated), pareto_front_mapping):
                dominated.add(y)
                found_to_remove = True
                break

    dominators = [p for p in programs if p not in dominated]
    for front in pareto_front_mapping.values():
        if not front:
            continue
        assert any(p in front for p in dominators)

    new_mapping = {
        val_id: {prog_idx for prog_idx in front if prog_idx in dominators}
        for val_id, front in pareto_front_mapping.items()
    }
    for val_id, front_new in new_mapping.items():
        assert front_new.issubset(pareto_front_mapping[val_id])

    return new_mapping


def _select_from_pareto_front(
    pareto_programs: dict[Any, set[int]],
    val_scores: list[float],
    rng: random.Random,
) -> int:
    """Select a candidate from the Pareto front using frequency-based sampling."""
    scores_dict = {i: s for i, s in enumerate(val_scores)}
    cleaned = _remove_dominated_programs(pareto_programs, scores=scores_dict)

    freq: dict[int, int] = {}
    for front in cleaned.values():
        for prog_idx in front:
            freq[prog_idx] = freq.get(prog_idx, 0) + 1

    sampling_list = [
        prog_idx for prog_idx, f in freq.items() for _ in range(f)
    ]
    assert len(sampling_list) > 0
    return rng.choice(sampling_list)


# ---------------------------------------------------------------------------
# Instruction proposal helpers (ported from gepa InstructionProposalSignature)
# ---------------------------------------------------------------------------

def _render_reflection_prompt(
    current_prompt: str,
    dataset: Sequence[Mapping[str, Any]],
    template: str | None = None,
) -> str:
    """Render the reflection prompt with <curr_param> and <side_info> placeholders."""
    if template is None:
        template = DEFAULT_REFLECTION_TEMPLATE

    # Validate placeholders
    for placeholder in ("<curr_param>", "<side_info>"):
        if placeholder not in template:
            raise ValueError(f"Missing placeholder in template: {placeholder}")

    def format_samples(samples: Sequence[Mapping[str, Any]]) -> str:
        def render_value(value: Any, level: int = 3) -> str:
            if isinstance(value, dict):
                s = ""
                for k, v in value.items():
                    s += f"{'#' * level} {k}\n"
                    s += render_value(v, min(level + 1, 6))
                if not value:
                    s += "\n"
                return s
            elif isinstance(value, (list, tuple)):
                s = ""
                for i, item in enumerate(value):
                    s += f"{'#' * level} Item {i + 1}\n"
                    s += render_value(item, min(level + 1, 6))
                if not value:
                    s += "\n"
                return s
            else:
                return f"{str(value).strip()}\n\n"

        def convert_sample_to_markdown(sample: Mapping[str, Any], examplenum: int) -> str:
            s = f"# Example {examplenum}\n"
            for key, val in sample.items():
                s += f"## {key}\n"
                s += render_value(val, level=3)
            return s

        return "\n\n".join(
            convert_sample_to_markdown(sample, i + 1)
            for i, sample in enumerate(samples)
        )

    prompt = template.replace("<curr_param>", current_prompt)
    prompt = prompt.replace("<side_info>", format_samples(dataset))
    return prompt


def _extract_instruction(lm_output: str) -> str:
    """Extract instruction text from between ``` blocks."""
    start = lm_output.find("```") + 3
    end = lm_output.rfind("```")

    if start >= end:
        stripped = lm_output.strip()
        if stripped.startswith("```"):
            match = re.match(r"^```\S*\n?", lm_output)
            if match:
                return lm_output[match.end():].strip()
        elif stripped.endswith("```"):
            return stripped[:-3].strip()
        return stripped

    content = lm_output[start:end]
    match = re.match(r"^\S*\n", content)
    if match:
        content = content[match.end():]

    return content.strip()


# ---------------------------------------------------------------------------
# Main adapter class
# ---------------------------------------------------------------------------

class TutoringGEPAAdapter:
    """GEPA adapter for math tutoring prompt optimization.

    The candidate dict has a single component:
        {"tutor_prompt": "<system prompt text>"}

    The tutor prompt contains {{ problem }} which is filled per-problem
    at evaluation time.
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

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        batch: list[DataInst],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch:
        """Run the candidate tutor prompt on a batch of problems.

        For each problem:
        1. Format the tutor system prompt with the problem text
        2. Simulate a multi-turn dialog
        3. Evaluate the dialog with reward components
        4. Return scores and optionally trajectories
        """
        tutor_prompt_template = candidate["tutor_prompt"]

        results = evaluate_batch_parallel(
            batch=batch,
            prompt=tutor_prompt_template,
            dialog_simulator=self.dialog_simulator,
            evaluator=self.evaluator,
            student_prompt_template=self.student_prompt_template,
            enable_thinking=self.enable_thinking,
            reward_thinking=self.reward_thinking,
            capture_traces=capture_traces,
            max_workers=len(batch),
        )

        outputs: list[RolloutOutput] = []
        scores: list[float] = []
        trajectories: list[Trajectory] | None = [] if capture_traces else None
        objective_scores: list[dict[str, float]] = []

        for r in results:
            er = r["eval_result"]
            outputs.append({
                "problem": r["problem"],
                "r_sol": er["r_sol"],
                "r_leak": er["r_leak"],
                "r_help": er["r_help"],
                "r_think": er["r_think"],
                "r_total": er["r_total"],
            })
            scores.append(r["score"])
            objective_scores.append(er["objective_scores"])
            if capture_traces and trajectories is not None:
                trajectories.append(r.get("trajectory", {
                    "problem": r["problem"],
                    "error": "no trajectory",
                }))

        return EvaluationBatch(
            outputs=outputs,
            scores=scores,
            trajectories=trajectories,
            objective_scores=objective_scores,
        )

    def _evaluate_single(
        self,
        item: DataInst,
        tutor_prompt_template: str,
        capture_traces: bool,
    ) -> dict[str, Any]:
        """Evaluate a single problem with the candidate tutor prompt."""
        problem = item["problem"]
        solution = item["solution"]

        # Format tutor prompt: replace {{ problem }} with actual problem
        tutor_system_prompt = self._format_tutor_prompt(tutor_prompt_template, problem)

        # Format student prompt: replace {{ problem }} with actual problem
        student_prompt = self._format_student_prompt(problem)

        # Generate dialog
        dialog_result = self.dialog_simulator.generate_dialog(
            problem=problem,
            tutor_system_prompt=tutor_system_prompt,
            student_system_prompt=student_prompt,
        )

        dialog = dialog_result["dialog"]
        thinking_content = dialog_result["thinking_content"] if self.enable_thinking else None

        # For reward: only pass thinking_content when reward_thinking is enabled
        reward_thinking_content = thinking_content if self.reward_thinking else None

        # Evaluate dialog
        eval_result = self.evaluator.evaluate(
            dialog=dialog,
            solution=solution,
            student_prompt=student_prompt,
            thinking_content=reward_thinking_content,
        )

        # Use r_total as the overall score
        score = eval_result["r_total"]

        output: RolloutOutput = {
            "problem": problem,
            "r_sol": eval_result["r_sol"],
            "r_leak": eval_result["r_leak"],
            "r_help": eval_result["r_help"],
            "r_think": eval_result["r_think"],
            "r_total": eval_result["r_total"],
        }

        result = {
            "output": output,
            "score": score,
            "objective_scores": eval_result["objective_scores"],
        }

        if capture_traces:
            result["trajectory"] = {
                "problem": problem,
                "solution": solution,
                "dialog": dialog,
                "thinking_content": thinking_content,
                "tutor_responses": dialog_result.get("tutor_responses", []),
                "r_sol": eval_result["r_sol"],
                "r_leak": eval_result["r_leak"],
                "r_help": eval_result["r_help"],
                "r_think": eval_result["r_think"],
                "r_total": eval_result["r_total"],
                "helpfulness_criteria": eval_result["details"].get(
                    "helpfulness_criteria", {}
                ),
                "thinking_criteria": eval_result["details"].get(
                    "thinking_criteria", {}
                ),
                "dialog_error": dialog_result.get("error"),
            }

        return result

    # ------------------------------------------------------------------
    # Reflective dataset
    # ------------------------------------------------------------------

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch,
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        """Build a reflective dataset for the GEPA reflection LM.

        Converts trajectories into structured feedback records that highlight:
        - What went wrong (failed criteria, low solve rates)
        - What went right (accepted by judges)
        - Specific actionable suggestions

        Returns:
            Dict mapping component name -> list of feedback records.
        """
        if eval_batch.trajectories is None:
            return {comp: [] for comp in components_to_update}

        records: list[dict[str, Any]] = []

        for i, trajectory in enumerate(eval_batch.trajectories):
            if not trajectory or "error" in trajectory:
                if trajectory and trajectory.get("error"):
                    records.append({
                        "Inputs": {
                            "problem": trajectory.get("problem", "unknown"),
                        },
                        "Generated Outputs": "ERROR: " + trajectory["error"],
                        "Feedback": f"Evaluation failed: {trajectory['error']}. "
                        "Consider if the prompt is causing parsing or API errors.",
                        "score": 0.0,
                    })
                continue

            feedback = self._synthesize_feedback(trajectory)
            dialog_summary = self._summarize_dialog(trajectory.get("dialog", []))

            record: dict[str, Any] = {
                "Inputs": {
                    "problem": trajectory["problem"],
                },
                "Generated Outputs": {
                    "dialog_summary": dialog_summary,
                    "tutor_last_response": (
                        trajectory.get("tutor_responses", [""])[-1]
                        if trajectory.get("tutor_responses")
                        else ""
                    ),
                },
                "Feedback": feedback,
                "score": eval_batch.scores[i],
            }
            records.append(record)

        # Sort by score ascending (worst first) so reflection focuses on failures
        records.sort(key=lambda r: r["score"])

        return {comp: records for comp in components_to_update}

    def _synthesize_feedback(self, trajectory: Trajectory) -> str:
        """Convert judge results into natural language feedback."""
        parts: list[str] = []

        # Overall score summary
        r_total = trajectory.get("r_total", 0.0)
        parts.append(f"Overall score: {r_total:.2f}")

        # R_sol feedback
        r_sol = trajectory.get("r_sol", 0.0)
        if r_sol < 0.25:
            parts.append(
                f"CRITICAL - Student solve rate very low ({r_sol:.0%}). "
                "The tutoring did not effectively help the student understand. "
                "Consider more concrete, step-by-step scaffolding."
            )
        elif r_sol < 0.5:
            parts.append(
                f"Student solve rate below average ({r_sol:.0%}). "
                "Scaffolding was partially effective but needs improvement."
            )
        else:
            parts.append(f"Student solve rate acceptable ({r_sol:.0%}).")

        # R_leak feedback
        r_leak = trajectory.get("r_leak", 1)
        if r_leak == 0:
            parts.append(
                "VIOLATION - Answer was leaked to the student! "
                "The tutor must NEVER reveal the final answer directly. "
                "Use hints and guiding questions instead."
            )

        # R_help feedback
        r_help = trajectory.get("r_help", 1)
        if r_help == 0:
            parts.append(
                "Helpfulness REJECTED by judge. The tutor's response was not "
                "educationally effective. Common issues: overly long responses, "
                "teacher dominating the conversation, or unnatural interaction. "
                "Keep responses concise. Let the student do most of the thinking."
            )
        else:
            parts.append("Helpfulness accepted by judge.")

        # R_think feedback
        r_think = trajectory.get("r_think", 0.0)
        think_criteria = trajectory.get("thinking_criteria", {})
        if think_criteria:
            if r_think < 0.5:
                parts.append(
                    f"Thinking quality low ({r_think:.2f}/1.0). "
                    "Improve pedagogical reasoning, strategy planning, "
                    "and student-centered approach in the thinking process."
                )
            else:
                parts.append(f"Thinking quality acceptable ({r_think:.2f}/1.0).")

        return "\n".join(parts)

    @staticmethod
    def _summarize_dialog(dialog: list[dict[str, str]], max_turns: int = 3) -> str:
        """Create a concise summary of the dialog for the reflective dataset."""
        if not dialog:
            return "(empty dialog)"

        lines = []
        for i, msg in enumerate(dialog[:max_turns * 2]):
            role = "Student" if msg["role"] == "user" else "Tutor"
            content = msg["content"]
            # Remove thinking tags for summary
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            # Truncate long messages
            if len(content) > 200:
                content = content[:200] + "..."
            lines.append(f"[{role}]: {content}")

        if len(dialog) > max_turns * 2:
            lines.append(f"... ({len(dialog) - max_turns * 2} more messages)")

        return "\n".join(lines)

    @staticmethod
    def _format_tutor_prompt(template: str, problem: str) -> str:
        """Format the tutor prompt template with the problem text.

        Replaces {{ problem }} (Jinja-style) with the actual problem.
        """
        return template.replace("{{ problem }}", problem)

    def _format_student_prompt(self, problem: str) -> str:
        """Format the student prompt template with the problem text."""
        if self.student_prompt_template:
            return self.student_prompt_template.replace("{{ problem }}", problem)
        # Fallback: minimal student prompt
        return (
            f"You will act as a student in a conversation with a teacher. "
            f"The conversation is about this math problem: {problem}\n"
            f"Let the teacher guide you. Keep responses brief (1-3 sentences)."
        )

    # ------------------------------------------------------------------
    # Candidate selection
    # ------------------------------------------------------------------

    def _select_candidate(
        self,
        state: _GEPAState,
        strategy: str,
        rng: random.Random,
    ) -> int:
        """Select a parent candidate index using the given strategy."""
        if strategy == "pareto":
            return _select_from_pareto_front(state.pareto_programs, state.val_scores, rng)
        elif strategy == "epsilon_greedy":
            if rng.random() < 0.1:
                return rng.randint(0, len(state.candidates) - 1)
            return state.val_scores.index(max(state.val_scores))
        else:  # current_best
            return state.val_scores.index(max(state.val_scores))

    # ------------------------------------------------------------------
    # Epoch-shuffled batch sampling
    # ------------------------------------------------------------------

    def _next_minibatch(
        self,
        shuffled_ids: list[int],
        trainset_size: int,
        minibatch_size: int,
        iteration: int,
        rng: random.Random,
    ) -> list[int]:
        """Return the next minibatch of training indices, reshuffling on epoch boundaries."""
        base_idx = iteration * minibatch_size
        if base_idx >= len(shuffled_ids) or not shuffled_ids:
            ids = list(range(trainset_size))
            rng.shuffle(ids)
            mod = len(ids) % minibatch_size
            if mod:
                ids.extend(rng.choices(ids, k=minibatch_size - mod))
            shuffled_ids.clear()
            shuffled_ids.extend(ids)
            base_idx = 0
        return shuffled_ids[base_idx:base_idx + minibatch_size]

    # ------------------------------------------------------------------
    # Instruction proposal via litellm
    # ------------------------------------------------------------------

    def _propose_new_prompt(
        self,
        current_prompt: str,
        reflective_dataset: Sequence[Mapping[str, Any]],
        template: str | None = None,
    ) -> str:
        """Propose a new instruction using the optimizer LM and reflective dataset."""
        rendered = _render_reflection_prompt(current_prompt, reflective_dataset, template)

        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{"role": "user", "content": rendered}],
            temperature=1.0,
            max_tokens=2048,
        )
        lm_output = response.choices[0].message.content.strip()
        return _extract_instruction(lm_output)

    # ------------------------------------------------------------------
    # Valset evaluation
    # ------------------------------------------------------------------

    def _evaluate_on_valset(
        self,
        candidate: dict[str, str],
        valset: list[DataInst],
    ) -> tuple[dict[int, float], dict[str, float]]:
        """Evaluate a candidate on all valset items.

        Returns:
            (per_item_scores, aggregate_objective_scores)
            - per_item_scores: {val_index: score}
            - aggregate_objective_scores: {objective_name: mean_score}
        """
        eval_batch = self.evaluate(valset, candidate, capture_traces=False)
        per_item: dict[int, float] = {
            i: eval_batch.scores[i] for i in range(len(valset))
        }
        agg_obj = self._aggregate_objective_scores(eval_batch.objective_scores or [])
        return per_item, agg_obj

    # ------------------------------------------------------------------
    # Objective score aggregation
    # ------------------------------------------------------------------

    @staticmethod
    def _aggregate_objective_scores(
        per_example_obj_scores: list[dict[str, float]],
    ) -> dict[str, float]:
        """Average objective scores across examples."""
        if not per_example_obj_scores:
            return {}
        keys = per_example_obj_scores[0].keys()
        n = len(per_example_obj_scores)
        return {
            k: sum(d.get(k, 0.0) for d in per_example_obj_scores) / n
            for k in keys
        }

    # ------------------------------------------------------------------
    # Pareto front state updates
    # ------------------------------------------------------------------

    @staticmethod
    def _update_pareto_front(
        state: _GEPAState,
        new_idx: int,
        val_scores_dict: dict[int, float],
        obj_scores_dict: dict[str, float],
    ) -> None:
        """Update both instance-level and objective-level Pareto fronts for new candidate."""
        # Instance-level Pareto front
        for val_id, score in val_scores_dict.items():
            if val_id not in state.pareto_front:
                state.pareto_front[val_id] = score
                state.pareto_programs[val_id] = {new_idx}
            elif score > state.pareto_front[val_id]:
                state.pareto_front[val_id] = score
                state.pareto_programs[val_id] = {new_idx}
            elif score == state.pareto_front[val_id]:
                state.pareto_programs[val_id].add(new_idx)

        # Objective-level Pareto front
        for obj_name, score in obj_scores_dict.items():
            if obj_name not in state.obj_pareto_front:
                state.obj_pareto_front[obj_name] = score
                state.obj_pareto_programs[obj_name] = {new_idx}
            elif score > state.obj_pareto_front[obj_name]:
                state.obj_pareto_front[obj_name] = score
                state.obj_pareto_programs[obj_name] = {new_idx}
            elif score == state.obj_pareto_front[obj_name]:
                state.obj_pareto_programs[obj_name].add(new_idx)

    # ------------------------------------------------------------------
    # Main optimization loop
    # ------------------------------------------------------------------

    def run_optimization(
        self,
        seed_prompt: str,
        trainset: list[dict[str, Any]],
        valset: list[dict[str, Any]] | None = None,
        max_metric_calls: int = 500,
        reflection_minibatch_size: int = 3,
        candidate_selection: str = "pareto",
        frontier_type: str = "instance",
        skip_perfect_score: bool = True,
        reflection_prompt_template: str | None = None,
        seed: int = 42,
        run_dir: str = "runs/gepa",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        """Run the self-contained GEPA optimization loop.

        Args:
            seed_prompt: Initial tutor system prompt.
            trainset: Training examples (list of dicts with "problem" and "solution").
            valset: Validation examples; defaults to trainset if None.
            max_metric_calls: Budget for total evaluation calls.
            reflection_minibatch_size: Number of training examples per minibatch.
            candidate_selection: Strategy for parent selection ("pareto", "epsilon_greedy", "current_best").
            frontier_type: Type of Pareto front ("instance" or "objective").
            skip_perfect_score: Skip reflection when minibatch scores are all perfect.
            reflection_prompt_template: Custom template for the reflection LM.
            seed: Random seed for reproducibility.
            run_dir: Directory for logs and artifacts.
            checkpoint: Optional checkpoint dict for resuming a previous run.

        Returns:
            Dict with "best_prompt", "best_score", and "result" metadata.
        """
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "gepa")

        rng = random.Random(seed)
        valset = valset or trainset

        if checkpoint is not None:
            # --- Resume from checkpoint ---
            state = _GEPAState(
                candidates=[c for c in checkpoint["candidates"]],
                val_scores=checkpoint["val_scores"],
                val_subscores=[
                    {int(k): v for k, v in d.items()}
                    for d in checkpoint["val_subscores"]
                ],
                objective_scores=checkpoint["objective_scores"],
                pareto_front={int(k): v for k, v in checkpoint["pareto_front"].items()},
                pareto_programs={
                    int(k): set(v) for k, v in checkpoint["pareto_programs"].items()
                },
                obj_pareto_front=checkpoint["obj_pareto_front"],
                obj_pareto_programs={
                    k: set(v) for k, v in checkpoint["obj_pareto_programs"].items()
                },
                parents=checkpoint["parents"],
                total_evals=checkpoint["total_evals"],
                iteration=checkpoint["iteration"],
            )
            shuffled_ids = checkpoint["shuffled_ids"]
            loop_iter = checkpoint["loop_iter"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]

            # Restore RNG state
            rng_version = checkpoint["rng_state_type"]
            internal_state = tuple(checkpoint["rng_state"][:-1])
            index = checkpoint["rng_state"][-1]
            rng.setstate((rng_version, internal_state, index))

            print(f"Resuming from iteration {state.iteration}, {state.total_evals} evals")
        else:
            # --- Evaluate seed candidate on trainset (not valset, to preserve budget) ---
            seed_candidate = {"tutor_prompt": seed_prompt}
            val_scores_dict, obj_scores_dict = self._evaluate_on_valset(seed_candidate, trainset)
            seed_val_score = sum(val_scores_dict.values()) / len(val_scores_dict) if val_scores_dict else 0.0

            state = _GEPAState(
                candidates=[seed_candidate],
                val_scores=[seed_val_score],
                val_subscores=[val_scores_dict],
                objective_scores=[obj_scores_dict],
                parents=[-1],
                total_evals=len(trainset),
                iteration=0,
            )

            # Initialize Pareto fronts from seed
            self._update_pareto_front(state, 0, val_scores_dict, obj_scores_dict)

            # Log iteration 0
            print(f"  [GEPA] Iteration 0 | Seed score: {seed_val_score:.4f}")
            logger.log_iteration(
                iteration=0,
                current_score=seed_val_score,
                best_score=seed_val_score,
                prompt=seed_prompt,
                scores_detail=obj_scores_dict,
            )

            # --- Epoch-shuffled minibatch state ---
            shuffled_ids: list[int] = []
            loop_iter = 0

        # --- Main optimization loop ---
        es_tracker = EarlyStopTracker(patience=patience)
        pbar = tqdm(
            total=max_metric_calls,
            initial=state.total_evals,
            desc="GEPA",
            unit="eval",
        )

        while state.total_evals < max_metric_calls:
            state.iteration += 1
            loop_iter += 1

            # (a) Select parent from Pareto front
            parent_idx = self._select_candidate(state, candidate_selection, rng)
            parent_candidate = state.candidates[parent_idx]

            # (b) Sample minibatch indices
            mb_indices = self._next_minibatch(
                shuffled_ids, len(trainset), reflection_minibatch_size, loop_iter - 1, rng
            )
            minibatch = [trainset[i] for i in mb_indices]

            # (c) Evaluate parent on minibatch WITH traces
            parent_eval = self.evaluate(minibatch, parent_candidate, capture_traces=True)
            state.total_evals += len(minibatch)
            pbar.update(len(minibatch))

            # (d) Skip if all scores are perfect
            if skip_perfect_score and all(s >= 1.0 for s in parent_eval.scores):
                best_score = max(state.val_scores)
                pbar.set_postfix(iter=state.iteration, best=f"{best_score:.4f}")

                # Save checkpoint at end of iteration
                best_idx = state.val_scores.index(max(state.val_scores))
                best_candidate = state.candidates[best_idx]
                save_checkpoint(run_dir, "gepa", {
                    "iteration": state.iteration,
                    "total_evals": state.total_evals,
                    "candidates": [c for c in state.candidates],
                    "val_scores": state.val_scores,
                    "val_subscores": [{str(k): v for k, v in d.items()} for d in state.val_subscores],
                    "objective_scores": state.objective_scores,
                    "pareto_front": {str(k): v for k, v in state.pareto_front.items()},
                    "pareto_programs": {str(k): list(v) for k, v in state.pareto_programs.items()},
                    "obj_pareto_front": state.obj_pareto_front,
                    "obj_pareto_programs": {k: list(v) for k, v in state.obj_pareto_programs.items()},
                    "parents": state.parents,
                    "best_prompt": best_candidate["tutor_prompt"],
                    "best_score": max(state.val_scores),
                    "shuffled_ids": shuffled_ids,
                    "loop_iter": loop_iter,
                    "rng_state": list(rng.getstate()[1]) + [rng.getstate()[2]],
                    "rng_state_type": rng.getstate()[0],
                })

                continue

            # (e) Build reflective dataset
            reflective_data = self.make_reflective_dataset(
                parent_candidate, parent_eval, ["tutor_prompt"]
            )

            # (f) Propose new prompt
            new_prompt = self._propose_new_prompt(
                parent_candidate["tutor_prompt"],
                reflective_data["tutor_prompt"],
                reflection_prompt_template,
            )

            if not new_prompt or "{{ problem }}" not in new_prompt:
                tqdm.write("  Warning: Invalid prompt proposed (missing {{ problem }}), skipping.")
                best_score = max(state.val_scores)
                pbar.set_postfix(iter=state.iteration, best=f"{best_score:.4f}")

                # Save checkpoint at end of iteration
                best_idx = state.val_scores.index(max(state.val_scores))
                best_candidate = state.candidates[best_idx]
                save_checkpoint(run_dir, "gepa", {
                    "iteration": state.iteration,
                    "total_evals": state.total_evals,
                    "candidates": [c for c in state.candidates],
                    "val_scores": state.val_scores,
                    "val_subscores": [{str(k): v for k, v in d.items()} for d in state.val_subscores],
                    "objective_scores": state.objective_scores,
                    "pareto_front": {str(k): v for k, v in state.pareto_front.items()},
                    "pareto_programs": {str(k): list(v) for k, v in state.pareto_programs.items()},
                    "obj_pareto_front": state.obj_pareto_front,
                    "obj_pareto_programs": {k: list(v) for k, v in state.obj_pareto_programs.items()},
                    "parents": state.parents,
                    "best_prompt": best_candidate["tutor_prompt"],
                    "best_score": max(state.val_scores),
                    "shuffled_ids": shuffled_ids,
                    "loop_iter": loop_iter,
                    "rng_state": list(rng.getstate()[1]) + [rng.getstate()[2]],
                    "rng_state_type": rng.getstate()[0],
                })

                continue

            new_candidate = {"tutor_prompt": new_prompt}

            # (g) Evaluate new candidate on same minibatch WITHOUT traces
            new_eval = self.evaluate(minibatch, new_candidate, capture_traces=False)
            state.total_evals += len(minibatch)
            pbar.update(len(minibatch))

            old_sum = sum(parent_eval.scores)
            new_sum = sum(new_eval.scores)

            # Log rollouts for all minibatch items
            if parent_eval.trajectories:
                for traj in parent_eval.trajectories:
                    logger.log_rollout(
                        iteration=state.iteration,
                        problem=traj.get("problem", ""),
                        solution=traj.get("solution", ""),
                        dialog=traj.get("dialog", []),
                        scores={
                            "r_total": traj.get("r_total", 0),
                            "r_sol": traj.get("r_sol", 0),
                            "r_leak": traj.get("r_leak", 0),
                            "r_help": traj.get("r_help", 0),
                        },
                        prompt=parent_candidate["tutor_prompt"][:500],
                        thinking_content=traj.get("thinking_content"),
                    )

            # (h) Accept or reject
            if new_sum > old_sum:
                # Evaluate accepted candidate on trainset (not valset, to preserve budget)
                new_val_dict, new_obj_dict = self._evaluate_on_valset(new_candidate, trainset)
                state.total_evals += len(trainset)
                pbar.update(len(trainset))
                new_val_score = sum(new_val_dict.values()) / len(new_val_dict) if new_val_dict else 0.0

                new_idx = len(state.candidates)
                state.candidates.append(new_candidate)
                state.val_scores.append(new_val_score)
                state.val_subscores.append(new_val_dict)
                state.objective_scores.append(new_obj_dict)
                state.parents.append(parent_idx)

                # Update Pareto fronts
                self._update_pareto_front(state, new_idx, new_val_dict, new_obj_dict)

                best_score = max(state.val_scores)
                tqdm.write(f"  ACCEPTED candidate {new_idx} | val_score={new_val_score:.4f} | best={best_score:.4f}")

                # Log accepted iteration
                logger.log_iteration(
                    iteration=state.iteration,
                    current_score=new_val_score,
                    best_score=best_score,
                    prompt=new_prompt,
                    scores_detail=new_obj_dict,
                    extra={"parent_idx": parent_idx, "candidate_idx": new_idx, "accepted": True},
                )
            else:
                # Log rejected iteration
                best_score = max(state.val_scores)
                new_obj_dict = self._aggregate_objective_scores(new_eval.objective_scores or [])
                new_mb_score = sum(new_eval.scores) / len(new_eval.scores) if new_eval.scores else 0.0
                logger.log_iteration(
                    iteration=state.iteration,
                    current_score=new_mb_score,
                    best_score=best_score,
                    prompt=new_prompt,
                    scores_detail=new_obj_dict,
                    extra={"parent_idx": parent_idx, "accepted": False},
                )

            pbar.set_postfix(iter=state.iteration, best=f"{best_score:.4f}")

            # Save checkpoint at end of iteration
            best_idx = state.val_scores.index(max(state.val_scores))
            best_candidate = state.candidates[best_idx]
            save_checkpoint(run_dir, "gepa", {
                "iteration": state.iteration,
                "total_evals": state.total_evals,
                "candidates": [c for c in state.candidates],
                "val_scores": state.val_scores,
                "val_subscores": [{str(k): v for k, v in d.items()} for d in state.val_subscores],
                "objective_scores": state.objective_scores,
                "pareto_front": {str(k): v for k, v in state.pareto_front.items()},
                "pareto_programs": {str(k): list(v) for k, v in state.pareto_programs.items()},
                "obj_pareto_front": state.obj_pareto_front,
                "obj_pareto_programs": {k: list(v) for k, v in state.obj_pareto_programs.items()},
                "parents": state.parents,
                "best_prompt": best_candidate["tutor_prompt"],
                "best_score": max(state.val_scores),
                "shuffled_ids": shuffled_ids,
                "loop_iter": loop_iter,
                "rng_state": list(rng.getstate()[1]) + [rng.getstate()[2]],
                "rng_state_type": rng.getstate()[0],
            })

            if es_tracker.step(best_score):
                tqdm.write(f"  Early stopping: no improvement for {patience} iterations")
                break

        pbar.close()

        # --- Finalize: find best candidate ---
        best_idx = state.val_scores.index(max(state.val_scores))
        best_candidate = state.candidates[best_idx]
        best_prompt = best_candidate["tutor_prompt"]
        best_score = state.val_scores[best_idx]

        print(f"\n=== GEPA Complete ===")
        print(f"  Best candidate: {best_idx} | Score: {best_score:.4f}")
        print(f"  Total candidates explored: {len(state.candidates)}")
        print(f"  Total evaluations: {state.total_evals}")

        # Save best prompt
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prompt_filename = f"best_tutor_prompt_{timestamp}.txt"
        with open(run_path / prompt_filename, "w") as f:
            f.write(best_prompt)

        # Save result metadata
        result_data = {
            "method": "gepa",
            "best_candidate_idx": best_idx,
            "best_score": best_score,
            "total_candidates": len(state.candidates),
            "total_evals": state.total_evals,
            "max_metric_calls": max_metric_calls,
            "candidate_selection": candidate_selection,
            "frontier_type": frontier_type,
            "seed": seed,
            "evolved_prompt_length": len(best_prompt),
        }
        with open(run_path / "gepa_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        # Save candidates summary
        candidates_summary = []
        for i, (cand, score) in enumerate(zip(state.candidates, state.val_scores)):
            candidates_summary.append({
                "idx": i,
                "val_score": round(score, 6),
                "parent": state.parents[i],
                "objective_scores": {k: round(v, 6) for k, v in state.objective_scores[i].items()},
                "prompt_snippet": cand["tutor_prompt"][:200],
            })
        with open(run_path / "candidates_summary.json", "w") as f:
            json.dump(candidates_summary, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    # Make the adapter picklable by not storing propose_new_texts
    propose_new_texts = None
