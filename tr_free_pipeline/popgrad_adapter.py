"""
PopGrad (Population Gradient Descent) adapter for OpenLearnLM.

Combines TextGrad's targeted feedback with EvoPrompt's population diversity.
Maintains a small population (3 prompts), applies TextGrad gradients to the
worst performer, and periodically injects diversity via mutation.

Targets: TextGrad's local optima risk + EvoPrompt's lack of targeted feedback.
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

MUTATION_PROMPT = """You are an expert prompt engineer. Create a diverse variant of this math tutoring
system prompt. Make meaningful changes to the tutoring strategy while preserving the core goal.

Current prompt (score: {score:.4f}):
{prompt}

Create a variant that explores a DIFFERENT tutoring approach — change the structure,
style, or pedagogical strategy. Must contain "{{{{ problem }}}}" as a placeholder.

Return ONLY the new system prompt, nothing else."""

POPULATION_SIZE = 3


class TutoringPopGradAdapter:
    """PopGrad adapter for math tutoring prompt optimization.

    Maintains a population of 3 prompts and combines:
    - TextGrad gradients (targeted feedback for worst performer)
    - Elitism (preserve best performer)
    - Periodic diversity injection (mutate best to replace worst)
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
    def diversity_interval(self) -> int:
        """TR: less frequent diversity injection (gradient more effective)."""
        return 8 if self.reward_thinking else 5

    @property
    def mutation_temperature(self) -> float:
        """TR: lower mutation temp (fine-tuning > exploration)."""
        return 0.7 if self.reward_thinking else 1.0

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
        max_iterations: int = 16,
        eval_batch_size: int = 10,
        run_dir: str = "runs/popgrad",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        """Run PopGrad optimization loop."""
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "popgrad")

        if checkpoint is not None:
            population = checkpoint["population"]
            pop_scores = checkpoint["pop_scores"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            start_iter = checkpoint["iteration"] + 1
            tqdm.write(f"Resumed from iteration {start_iter}, best={best_score:.4f}")
        else:
            # Initialize population: seed + 2 mutations
            population = [seed_prompt]
            for _ in range(POPULATION_SIZE - 1):
                mutated = self._mutate(seed_prompt, 0.0)
                if mutated and "{{ problem }}" in mutated:
                    population.append(mutated)
                else:
                    population.append(seed_prompt)

            # Evaluate initial population
            pop_scores = [0.0] * POPULATION_SIZE
            best_prompt = seed_prompt
            best_score = float("-inf")
            start_iter = 0

        es_tracker = EarlyStopTracker(patience=patience)
        pbar = tqdm(
            range(start_iter, max_iterations),
            desc="PopGrad",
            initial=start_iter,
            total=max_iterations,
        )

        for iteration in pbar:
            # Step 1: Evaluate all population members on SAME batch
            batch = random.sample(trainset, min(eval_batch_size, len(trainset)))
            all_details = []

            for p_idx, prompt in enumerate(population):
                score, details = self._evaluate_on_batch(
                    prompt, batch,
                    logger=logger if p_idx == 0 else None,
                    iteration=iteration + 1,
                )
                pop_scores[p_idx] = score
                all_details.append(details)

            # Step 2: Rank population
            ranked = sorted(range(POPULATION_SIZE), key=lambda i: pop_scores[i], reverse=True)
            best_idx = ranked[0]
            worst_idx = ranked[-1]

            pbar.set_postfix(
                best_pop=f"{pop_scores[best_idx]:.4f}",
                worst_pop=f"{pop_scores[worst_idx]:.4f}",
                best=f"{best_score:.4f}",
            )

            if pop_scores[best_idx] > best_score:
                best_score = pop_scores[best_idx]
                best_prompt = population[best_idx]
                tqdm.write(f"  New best! Score: {best_score:.4f}")

            logger.log_iteration(
                iteration + 1, pop_scores[best_idx], best_score,
                population[best_idx],
                extra={"pop_scores": pop_scores[:], "ranked": ranked},
            )

            # Step 3: Apply TextGrad gradient to worst performer
            if iteration % self.diversity_interval == self.diversity_interval - 1:
                # Diversity injection: replace worst with mutation of best
                mutated = self._mutate(population[best_idx], pop_scores[best_idx])
                if mutated and "{{ problem }}" in mutated:
                    population[worst_idx] = mutated
                    tqdm.write(f"  Diversity injection at iter {iteration+1}")
            else:
                # TextGrad gradient on worst
                gradient = self._compute_gradient(
                    population[worst_idx], all_details[worst_idx], pop_scores[worst_idx],
                )
                updated = self._apply_gradient(population[worst_idx], gradient)
                if updated and "{{ problem }}" in updated:
                    population[worst_idx] = updated
                else:
                    tqdm.write("  Warning: Invalid gradient update, keeping current")

            save_checkpoint(run_dir, "popgrad", {
                "iteration": iteration,
                "population": population,
                "pop_scores": pop_scores,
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
            "method": "popgrad",
            "iterations": max_iterations,
            "population_size": POPULATION_SIZE,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
        }
        with open(run_path / "popgrad_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _evaluate_on_batch(
        self,
        prompt: str,
        batch: list[dict[str, Any]],
        logger: OptimizationLogger | None = None,
        iteration: int = -1,
    ) -> tuple[float, list[dict[str, Any]]]:
        """Evaluate a prompt on a specific batch."""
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
        return avg_score, details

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

        eval_summary = "\n".join(summary_lines)

        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": GRADIENT_PROMPT.format(
                    prompt=prompt[:800],
                    eval_summary=eval_summary,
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

    def _mutate(self, prompt: str, score: float) -> str:
        """Create a diverse mutation of a prompt."""
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": MUTATION_PROMPT.format(
                    prompt=prompt[:800],
                    score=score,
                ),
            }],
            temperature=self.mutation_temperature,
            max_tokens=1024,
        )
        return response.choices[0].message.content.strip()
