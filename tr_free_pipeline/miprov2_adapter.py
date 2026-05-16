"""
MIPROv2 adapter for OpenLearnLM.

MIPROv2 (Multiprompt Instruction PRoposal Optimizer v2) uses Bayesian
optimization to co-optimize instructions and few-shot demonstrations.

Reference: Opsahl-Ong et al., 2024 (arXiv:2406.11695)
    pip install dspy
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
from tr_free_pipeline.dialog_simulator import DialogSimulator
from tr_free_pipeline.early_stopping import EarlyStopTracker
from tr_free_pipeline.evaluator import TutoringEvaluator
from tr_free_pipeline.logger import OptimizationLogger
from tr_free_pipeline.parallel_eval import evaluate_batch_parallel


INSTRUCTION_PROPOSAL_PROMPT = """You are an expert prompt engineer. Based on the task description and
example interactions below, propose an improved instruction for a math tutoring system.

Task: A tutor guides a student through a math problem using Socratic questioning.
The tutor must never reveal the answer but help the student discover it themselves.

{demo_section}

Previous best instruction (score: {best_score:.4f}):
{best_instruction}

Propose a new instruction that improves tutoring effectiveness.
Must contain "{{{{ problem }}}}" as the placeholder for the math problem.
Focus on: scaffolding strategy, hint quality, and student engagement.

Return ONLY the new instruction, nothing else."""


class TutoringMIPROv2Adapter:
    """MIPROv2 adapter for math tutoring prompt optimization.

    Combines instruction optimization with demonstration mining
    using Bayesian-inspired selection.
    """

    def __init__(
        self,
        dialog_simulator: DialogSimulator,
        evaluator: TutoringEvaluator,
        optimizer_model: str = "openai/gpt-4o-mini",
        student_prompt_template: str = "",
        enable_thinking: bool = False,
        reward_thinking: bool = False,
        num_candidates: int = 5,
    ):
        self.dialog_simulator = dialog_simulator
        self.evaluator = evaluator
        self.optimizer_model = optimizer_model
        self.student_prompt_template = student_prompt_template
        self.enable_thinking = enable_thinking
        self.reward_thinking = reward_thinking
        self.num_candidates = num_candidates

    def run_optimization(
        self,
        seed_prompt: str,
        trainset: list[dict[str, Any]],
        valset: list[dict[str, Any]] | None = None,
        max_iterations: int = 50,
        eval_batch_size: int = 10,
        run_dir: str = "runs/miprov2",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        """Run MIPROv2 optimization loop.

        Alternates between:
        1. Propose candidate instructions
        2. Evaluate candidates
        3. Select best via Bayesian-inspired scoring (UCB)
        """
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "miprov2")

        if checkpoint is not None:
            # Resume from checkpoint
            candidates = checkpoint["candidates"]
            demos = checkpoint["demos"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            start_iter = checkpoint["iteration"] + 1
            tqdm.write(f"Resumed from checkpoint at iteration {checkpoint['iteration']}, best={best_score:.4f}")
        else:
            # Mine demonstrations from trainset
            demos = self._mine_demonstrations(seed_prompt, trainset)
            tqdm.write(f"Mined {len(demos)} demonstrations")

            # Track candidates: {prompt: [scores]}
            candidates: dict[str, list[float]] = {seed_prompt: []}
            best_prompt = seed_prompt
            best_score = -1.0

            # Evaluate seed
            seed_score = self._evaluate_prompt(seed_prompt, trainset, eval_batch_size, logger=logger, iteration=0)
            candidates[seed_prompt].append(seed_score)
            best_score = seed_score
            logger.log_iteration(0, seed_score, best_score, best_prompt)
            tqdm.write(f"Seed score: {seed_score:.4f}")
            start_iter = 0

        es_tracker = EarlyStopTracker(patience=patience)
        pbar = tqdm(range(start_iter, max_iterations), desc="MIPROv2", initial=start_iter, total=max_iterations)
        for iteration in pbar:
            # Step 1: Propose new candidates
            new_prompts = self._propose_candidates(best_prompt, best_score, demos)
            for p in new_prompts:
                if p not in candidates and "{{ problem }}" in p:
                    candidates[p] = []

            # Step 2: Select candidate to evaluate (UCB)
            candidate = self._ucb_select(candidates, iteration + 1)
            if candidate is None:
                continue

            # Step 3: Evaluate
            score = self._evaluate_prompt(candidate, trainset, eval_batch_size, logger=logger, iteration=iteration + 1)
            candidates[candidate].append(score)

            avg = sum(candidates[candidate]) / len(candidates[candidate])

            if avg > best_score:
                best_score = avg
                best_prompt = candidate
                tqdm.write(f"  Iter {iteration+1}: New best! Avg score: {best_score:.4f}")
            else:
                pbar.set_postfix(best=f"{best_score:.4f}", score=f"{score:.4f}")

            logger.log_iteration(iteration + 1, score, best_score, best_prompt)

            save_checkpoint(run_dir, "miprov2", {
                "iteration": iteration,
                "candidates": {k: v for k, v in candidates.items()},
                "demos": demos,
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
            "method": "miprov2",
            "iterations": max_iterations,
            "best_score": best_score,
            "total_candidates": len(candidates),
            "demos_mined": len(demos),
            "evolved_prompt_length": len(best_prompt),
        }
        with open(run_path / "miprov2_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _mine_demonstrations(
        self, prompt: str, trainset: list[dict[str, Any]], n_demos: int = 5
    ) -> list[dict[str, Any]]:
        """Mine good demonstrations from trainset for few-shot context."""
        sample = random.sample(trainset, min(n_demos * 2, len(trainset)))
        demos = []

        for item in sample[:n_demos]:
            try:
                problem = item["problem"]
                solution = item["solution"]
                tutor_prompt = prompt.replace("{{ problem }}", problem)
                student_prompt = self._format_student_prompt(problem)

                dialog_result = self.dialog_simulator.generate_dialog(
                    problem=problem,
                    tutor_system_prompt=tutor_prompt,
                    student_system_prompt=student_prompt,
                )

                thinking_content = (
                    dialog_result["thinking_content"]
                    if self.enable_thinking and self.reward_thinking
                    else None
                )

                eval_result = self.evaluator.evaluate(
                    dialog=dialog_result["dialog"],
                    solution=solution,
                    student_prompt=student_prompt,
                    thinking_content=thinking_content,
                )

                if eval_result["r_total"] > 0.5:
                    demos.append({
                        "problem": problem,
                        "dialog_summary": self._summarize_dialog(dialog_result["dialog"]),
                        "score": eval_result["r_total"],
                    })
            except Exception:
                continue

        return demos

    def _propose_candidates(
        self, best_prompt: str, best_score: float, demos: list[dict[str, Any]]
    ) -> list[str]:
        """Propose new candidate instructions."""
        demo_section = ""
        if demos:
            demo_lines = []
            for d in demos[:3]:
                demo_lines.append(
                    f"Example (score {d['score']:.2f}):\n"
                    f"Problem: {d['problem'][:100]}\n"
                    f"Dialog: {d['dialog_summary'][:200]}\n"
                )
            demo_section = "Example interactions:\n" + "\n".join(demo_lines)

        candidates = []
        for _ in range(self.num_candidates):
            try:
                response = litellm.completion(
                    model=self.optimizer_model,
                    messages=[{
                        "role": "user",
                        "content": INSTRUCTION_PROPOSAL_PROMPT.format(
                            demo_section=demo_section,
                            best_score=best_score,
                            best_instruction=best_prompt[:500],
                        ),
                    }],
                    temperature=1.0,
                    max_tokens=1024,
                )
                candidates.append(response.choices[0].message.content.strip())
            except Exception:
                continue

        return candidates

    def _ucb_select(
        self, candidates: dict[str, list[float]], total_rounds: int
    ) -> str | None:
        """Select candidate using UCB1 (Upper Confidence Bound)."""
        import math

        best_ucb = -float("inf")
        best_candidate = None

        for prompt, scores in candidates.items():
            if not scores:
                # Unexplored candidate gets priority
                return prompt

            avg = sum(scores) / len(scores)
            exploration = math.sqrt(2 * math.log(total_rounds + 1) / len(scores))
            ucb = avg + exploration

            if ucb > best_ucb:
                best_ucb = ucb
                best_candidate = prompt

        return best_candidate

    def _evaluate_prompt(
        self,
        prompt: str,
        trainset: list[dict[str, Any]],
        batch_size: int,
        logger: OptimizationLogger | None = None,
        iteration: int = 0,
    ) -> float:
        """Evaluate a prompt on a random batch from trainset."""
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
        for idx, r in enumerate(results):
            scores.append(r["score"])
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
        return sum(scores) / len(scores) if scores else 0.0

    @staticmethod
    def _summarize_dialog(dialog: list[dict[str, str]], max_turns: int = 2) -> str:
        if not dialog:
            return "(empty)"
        lines = []
        for msg in dialog[: max_turns * 2]:
            role = "Student" if msg["role"] == "user" else "Tutor"
            content = msg["content"][:100]
            lines.append(f"[{role}]: {content}")
        return "\n".join(lines)

    def _format_student_prompt(self, problem: str) -> str:
        if self.student_prompt_template:
            return self.student_prompt_template.replace("{{ problem }}", problem)
        return (
            f"You will act as a student in a conversation with a teacher. "
            f"The conversation is about this math problem: {problem}\n"
            f"Let the teacher guide you. Keep responses brief (1-3 sentences)."
        )
