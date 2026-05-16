"""
EvoPrompt adapter for OpenLearnLM.

EvoPrompt combines evolutionary algorithms (GA + DE) with LLM-based
mutation/crossover operators to evolve prompts.

Reference: Guo et al., 2023 (arXiv:2309.08532, ICLR 2024)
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


GA_CROSSOVER_PROMPT = """You are an expert prompt engineer. Given two parent prompts for a math tutoring system,
create a child prompt that combines the best aspects of both parents.

Parent 1 (score: {score1:.4f}):
{prompt1}

Parent 2 (score: {score2:.4f}):
{prompt2}

Create an improved child prompt that:
- Combines effective strategies from both parents
- Contains "{{{{ problem }}}}" as a placeholder for the math problem
- Guides students with hints, never reveals the answer
- Keeps tutor responses concise

Return ONLY the new system prompt, nothing else."""

GA_MUTATION_PROMPT = """You are an expert prompt engineer. Mutate this math tutoring system prompt
to improve its effectiveness. Make targeted changes while preserving what works.

Current prompt (score: {score:.4f}):
{prompt}

Improve the prompt by:
- Strengthening weak areas (hint quality, scaffolding, conciseness)
- The prompt must contain "{{{{ problem }}}}" as a placeholder
- Never reveal the answer directly to students

Return ONLY the mutated system prompt, nothing else."""

DE_MUTATION_PROMPT = """You are an expert prompt engineer. Use differential evolution to create a new prompt.

Base prompt (score: {score_base:.4f}):
{prompt_base}

Difference between these two prompts should guide the mutation:
Prompt A (score: {score_a:.4f}):
{prompt_a}

Prompt B (score: {score_b:.4f}):
{prompt_b}

Create a new prompt that applies the difference (improvements from A to B) to the base prompt.
Must contain "{{{{ problem }}}}" as a placeholder. Never reveal answers to students.

Return ONLY the new system prompt, nothing else."""


class TutoringEvoPromptAdapter:
    """EvoPrompt adapter for math tutoring prompt optimization.

    Maintains a population of prompts and evolves them using
    GA (crossover + mutation) and DE (differential evolution) operators.
    """

    def __init__(
        self,
        dialog_simulator: DialogSimulator,
        evaluator: TutoringEvaluator,
        optimizer_model: str = "openai/gpt-4o-mini",
        student_prompt_template: str = "",
        enable_thinking: bool = False,
        reward_thinking: bool = False,
        population_size: int = 5,
        strategy: str = "ga",  # "ga" or "de"
    ):
        self.dialog_simulator = dialog_simulator
        self.evaluator = evaluator
        self.optimizer_model = optimizer_model
        self.student_prompt_template = student_prompt_template
        self.enable_thinking = enable_thinking
        self.reward_thinking = reward_thinking
        self.population_size = population_size
        self.strategy = strategy

    def run_optimization(
        self,
        seed_prompt: str,
        trainset: list[dict[str, Any]],
        valset: list[dict[str, Any]] | None = None,
        max_generations: int = 30,
        eval_batch_size: int = 10,
        run_dir: str = "runs/evoprompt",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        """Run EvoPrompt optimization loop."""
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "evoprompt")

        if checkpoint is not None:
            # Resume from checkpoint
            population = checkpoint["population"]
            scores = checkpoint["scores"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            start_gen = checkpoint["generation"] + 1
            tqdm.write(f"Resumed from checkpoint at generation {checkpoint['generation']}, best={best_score:.4f}")
        else:
            # Initialize population with seed variants
            population = self._initialize_population(seed_prompt)

            # Evaluate initial population
            scores = []
            for i, prompt in tqdm(enumerate(population), total=len(population), desc="Init population"):
                score = self._evaluate_prompt(prompt, trainset, eval_batch_size, logger=logger, iteration=0)
                scores.append(score)
                tqdm.write(f"  [{i+1}/{len(population)}] Score: {score:.4f}")

            best_idx = max(range(len(scores)), key=lambda i: scores[i])
            best_prompt = population[best_idx]
            best_score = scores[best_idx]
            logger.log_iteration(0, best_score, best_score, best_prompt)
            tqdm.write(f"Initial best: {best_score:.4f}")
            start_gen = 0

        es_tracker = EarlyStopTracker(patience=patience)
        pbar = tqdm(range(start_gen, max_generations), desc=f"EvoPrompt ({self.strategy.upper()})", initial=start_gen, total=max_generations)
        for gen in pbar:
            new_population = []
            new_scores = []

            for i in range(len(population)):
                if self.strategy == "de":
                    child = self._de_mutation(population, scores, i)
                else:
                    child = self._ga_evolve(population, scores)

                if not child or "{{ problem }}" not in child:
                    new_population.append(population[i])
                    new_scores.append(scores[i])
                    continue

                child_score = self._evaluate_prompt(child, trainset, eval_batch_size, logger=logger, iteration=gen + 1)

                # Selection: keep better of parent vs child
                if child_score >= scores[i]:
                    new_population.append(child)
                    new_scores.append(child_score)
                else:
                    new_population.append(population[i])
                    new_scores.append(scores[i])

            population = new_population
            scores = new_scores

            gen_best_idx = max(range(len(scores)), key=lambda i: scores[i])
            if scores[gen_best_idx] > best_score:
                best_score = scores[gen_best_idx]
                best_prompt = population[gen_best_idx]
                tqdm.write(f"  Gen {gen+1}: New best! Score: {best_score:.4f}")
            else:
                pbar.set_postfix(best=f"{best_score:.4f}")

            logger.log_iteration(gen + 1, scores[gen_best_idx], best_score, best_prompt)

            save_checkpoint(run_dir, "evoprompt", {
                "generation": gen,
                "population": population,
                "scores": scores,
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
            "method": "evoprompt",
            "strategy": self.strategy,
            "generations": max_generations,
            "population_size": self.population_size,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
        }
        with open(run_path / "evoprompt_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _initialize_population(self, seed_prompt: str) -> list[str]:
        """Create initial population by mutating the seed prompt."""
        population = [seed_prompt]
        for i in range(self.population_size - 1):
            try:
                mutated = self._llm_mutate(seed_prompt, 0.5)
                if mutated and "{{ problem }}" in mutated:
                    population.append(mutated)
                else:
                    population.append(seed_prompt)
            except Exception:
                population.append(seed_prompt)
        return population

    def _ga_evolve(self, population: list[str], scores: list[float]) -> str:
        """GA: tournament selection -> crossover -> mutation."""
        # Tournament selection (2 parents)
        idxs = random.sample(range(len(population)), min(4, len(population)))
        idxs.sort(key=lambda i: scores[i], reverse=True)
        p1_idx, p2_idx = idxs[0], idxs[1]

        # Crossover
        child = self._llm_crossover(
            population[p1_idx], scores[p1_idx],
            population[p2_idx], scores[p2_idx],
        )
        if not child:
            return population[p1_idx]

        # Mutation (30% chance)
        if random.random() < 0.3:
            mutated = self._llm_mutate(child, scores[p1_idx])
            if mutated and "{{ problem }}" in mutated:
                child = mutated

        return child

    def _de_mutation(
        self, population: list[str], scores: list[float], target_idx: int
    ) -> str:
        """DE: base + F * (a - b) style mutation via LLM."""
        candidates = [i for i in range(len(population)) if i != target_idx]
        if len(candidates) < 3:
            return self._llm_mutate(population[target_idx], scores[target_idx])

        base_idx, a_idx, b_idx = random.sample(candidates, 3)

        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": DE_MUTATION_PROMPT.format(
                    prompt_base=population[base_idx][:500],
                    score_base=scores[base_idx],
                    prompt_a=population[a_idx][:500],
                    score_a=scores[a_idx],
                    prompt_b=population[b_idx][:500],
                    score_b=scores[b_idx],
                ),
            }],
            temperature=1.0,
            max_tokens=1024,
        )
        return response.choices[0].message.content.strip()

    def _llm_crossover(
        self, prompt1: str, score1: float, prompt2: str, score2: float
    ) -> str:
        """Use LLM to crossover two prompts."""
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": GA_CROSSOVER_PROMPT.format(
                    prompt1=prompt1[:500], score1=score1,
                    prompt2=prompt2[:500], score2=score2,
                ),
            }],
            temperature=1.0,
            max_tokens=1024,
        )
        return response.choices[0].message.content.strip()

    def _llm_mutate(self, prompt: str, score: float) -> str:
        """Use LLM to mutate a prompt."""
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": GA_MUTATION_PROMPT.format(
                    prompt=prompt[:500], score=score,
                ),
            }],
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

    def _format_student_prompt(self, problem: str) -> str:
        if self.student_prompt_template:
            return self.student_prompt_template.replace("{{ problem }}", problem)
        return (
            f"You will act as a student in a conversation with a teacher. "
            f"The conversation is about this math problem: {problem}\n"
            f"Let the teacher guide you. Keep responses brief (1-3 sentences)."
        )
