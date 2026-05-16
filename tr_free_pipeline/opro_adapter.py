"""
OPRO (Optimization by PROmpting) adapter for OpenLearnLM.

OPRO uses the LLM itself as an optimizer: it maintains a history of
(prompt, score) pairs and asks the LLM to propose a better prompt
based on this history.

Reference: Yang et al., Google DeepMind, 2023 (arXiv:2309.03409, ICLR 2024)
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


META_PROMPT_TEMPLATE = """You are an expert prompt engineer optimizing a math tutoring system prompt.

Below are previous tutor system prompts and their scores (higher is better, max 1.0).
The score measures: student solve rate, no answer leakage, and educational helpfulness.

{history_section}

Based on these results, generate a new and improved tutor system prompt.
The prompt must contain "{{{{ problem }}}}" as a placeholder for the math problem.

Key requirements:
- Guide students with hints and questions, never reveal the answer
- Keep tutor responses concise (2-4 sentences)
- Scaffold step-by-step reasoning

Return ONLY the new system prompt, nothing else."""


class TutoringOPROAdapter:
    """OPRO adapter for math tutoring prompt optimization.

    Maintains a scored history of prompts and uses an LLM to propose
    better prompts based on that history.
    """

    def __init__(
        self,
        dialog_simulator: DialogSimulator,
        evaluator: TutoringEvaluator,
        optimizer_model: str = "openai/gpt-4o-mini",
        student_prompt_template: str = "",
        enable_thinking: bool = False,
        reward_thinking: bool = False,
        history_size: int = 20,
    ):
        self.dialog_simulator = dialog_simulator
        self.evaluator = evaluator
        self.optimizer_model = optimizer_model
        self.student_prompt_template = student_prompt_template
        self.enable_thinking = enable_thinking
        self.reward_thinking = reward_thinking
        self.history_size = history_size

    def run_optimization(
        self,
        seed_prompt: str,
        trainset: list[dict[str, Any]],
        valset: list[dict[str, Any]] | None = None,
        max_iterations: int = 50,
        eval_batch_size: int = 10,
        run_dir: str = "runs/opro",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        """Run OPRO optimization loop."""
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "opro")

        # History: list of (prompt, score)
        history: list[tuple[str, float]] = []
        best_prompt = seed_prompt
        best_score = -1.0
        start_iter = 0

        if checkpoint is not None:
            # Resume from checkpoint
            history = [(p, s) for p, s in checkpoint["history"]]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            start_iter = checkpoint["iteration"] + 1
        else:
            # Evaluate seed prompt
            seed_score = self._evaluate_prompt(seed_prompt, trainset, eval_batch_size, logger=logger, iteration=0)
            history.append((seed_prompt, seed_score))
            best_score = seed_score
            tqdm.write(f"  Seed prompt score: {seed_score:.4f}")

        es_tracker = EarlyStopTracker(patience=patience)
        pbar = tqdm(range(start_iter, max_iterations), desc="OPRO", initial=start_iter, total=max_iterations)
        for iteration in pbar:

            # Generate new prompt using LLM
            new_prompt = self._propose_prompt(history)
            if not new_prompt or "{{ problem }}" not in new_prompt:
                tqdm.write("  Warning: Invalid prompt generated, retrying...")
                continue

            # Evaluate new prompt
            score = self._evaluate_prompt(new_prompt, trainset, eval_batch_size, logger=logger, iteration=iteration + 1)
            history.append((new_prompt, score))
            pbar.set_postfix(score=f"{score:.4f}", best=f"{best_score:.4f}")
            logger.log_iteration(iteration + 1, score, best_score, new_prompt if new_prompt else best_prompt)

            # Keep history bounded
            if len(history) > self.history_size:
                # Keep top performers
                history.sort(key=lambda x: x[1], reverse=True)
                history = history[: self.history_size]

            if score > best_score:
                best_score = score
                best_prompt = new_prompt
                tqdm.write(f"  New best! Score: {best_score:.4f}")

            save_checkpoint(run_dir, "opro", {
                "iteration": iteration,
                "history": [[p, s] for p, s in history],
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

        # Save result
        result_data = {
            "method": "opro",
            "iterations": max_iterations,
            "best_score": best_score,
            "history_size": len(history),
            "evolved_prompt_length": len(best_prompt),
        }
        with open(run_path / "opro_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _propose_prompt(self, history: list[tuple[str, float]]) -> str:
        """Ask the optimizer LLM to propose a new prompt based on history."""
        # Build history section (show recent, sorted by score)
        sorted_history = sorted(history, key=lambda x: x[1])
        history_lines = []
        for prompt, score in sorted_history[-10:]:  # Show top 10
            truncated = prompt[:200] + "..." if len(prompt) > 200 else prompt
            history_lines.append(f"Score: {score:.4f}\nPrompt: {truncated}\n")

        history_section = "\n".join(history_lines) if history_lines else "(No history yet)"
        meta_prompt = META_PROMPT_TEMPLATE.format(history_section=history_section)

        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{"role": "user", "content": meta_prompt}],
            temperature=1.0,
            max_tokens=1024,
        )
        return response.choices[0].message.content.strip()

    def _evaluate_prompt(
        self,
        prompt: str,
        trainset: list[dict[str, Any]],
        batch_size: int,
        logger: OptimizationLogger | None = None,
        iteration: int = -1,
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

    def _format_student_prompt(self, problem: str) -> str:
        if self.student_prompt_template:
            return self.student_prompt_template.replace("{{ problem }}", problem)
        return (
            f"You will act as a student in a conversation with a teacher. "
            f"The conversation is about this math problem: {problem}\n"
            f"Let the teacher guide you. Keep responses brief (1-3 sentences)."
        )
