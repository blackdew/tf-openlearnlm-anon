"""
ParetoGrad (Multi-Objective Pareto Gradient Optimization) adapter for OpenLearnLM.

Maintains a population of prompts on the Pareto front across 3 objectives:
ΔSolve (maximize), 1-Leak (maximize), Help (maximize).
Uses NSGA-II-inspired non-dominated sorting and crowding distance.

Key insight: r_total's single scalar hides objective trade-offs.
Pareto optimization finds the full trade-off surface.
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

WEAKNESS_GRADIENT_PROMPT = """You are optimizing a math tutoring prompt. Focus on its WEAKEST metric.

System prompt:
{prompt}

Performance across 3 objectives:
- Solve rate: {solve_rate:.2f} (maximize)
- Non-leak rate: {nonleak_rate:.2f} (maximize, 1 - leak_rate)
- Helpfulness: {help_rate:.2f} (maximize)

Weakest metric: {weakest_name} = {weakest_value:.2f}

Evaluation details ({n_examples} examples):
{eval_summary}

Suggest specific changes to improve {weakest_name} without significantly hurting other metrics.
Be concise and actionable."""

UPDATE_PROMPT = """Update this math tutoring prompt based on the feedback.

Current prompt:
{prompt}

Feedback:
{gradient}

The prompt must contain "{{{{ problem }}}}" as a placeholder.
Preserve strengths while fixing the identified weakness.

Return ONLY the updated system prompt, nothing else."""

CROSSOVER_PROMPT = """Combine the strengths of these two math tutoring prompts.

Prompt A (strengths: {strengths_a}):
{prompt_a}

Prompt B (strengths: {strengths_b}):
{prompt_b}

Create a new prompt that combines the best elements of both.
The prompt must contain "{{{{ problem }}}}" as a placeholder.

Return ONLY the combined prompt, nothing else."""

MUTATION_PROMPT = """Create a diverse variant of this math tutoring prompt.

Original:
{prompt}

Create a meaningfully different version that:
1. Keeps the same goal (help student learn math without revealing answers)
2. Uses a DIFFERENT pedagogical approach or structure
3. Maintains the "{{{{ problem }}}}" placeholder

Return ONLY the new prompt, nothing else."""


class TutoringParetoGradAdapter:
    """Multi-objective Pareto optimization with population."""

    def __init__(
        self,
        dialog_simulator: DialogSimulator,
        evaluator: TutoringEvaluator,
        optimizer_model: str = "openai/gpt-4o-mini",
        student_prompt_template: str = "",
        enable_thinking: bool = False,
        reward_thinking: bool = False,
        population_size: int = 5,
    ):
        self.dialog_simulator = dialog_simulator
        self.evaluator = evaluator
        self.optimizer_model = optimizer_model
        self.student_prompt_template = student_prompt_template
        self.enable_thinking = enable_thinking
        self.reward_thinking = reward_thinking
        self.population_size = population_size

    def run_optimization(
        self,
        seed_prompt: str,
        trainset: list[dict[str, Any]],
        valset: list[dict[str, Any]] | None = None,
        max_iterations: int = 20,
        eval_batch_size: int = 10,
        run_dir: str = "runs/paretograd",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "paretograd")

        if checkpoint is not None:
            population = checkpoint["population"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            start_iter = checkpoint["iteration"] + 1
        else:
            # Initialize population
            tqdm.write("Initializing population...")
            population = [{"prompt": seed_prompt, "objectives": None}]

            # Generate diverse variants
            for i in range(self.population_size - 1):
                variant = self._mutate(seed_prompt)
                if variant and "{{ problem }}" in variant:
                    population.append({"prompt": variant, "objectives": None})
                else:
                    population.append({"prompt": seed_prompt, "objectives": None})

            tqdm.write(f"  Population size: {len(population)}")
            best_prompt = seed_prompt
            best_score = float("-inf")
            start_iter = 0

        es_tracker = EarlyStopTracker(patience=patience)
        pbar = tqdm(range(start_iter, max_iterations), desc="ParetoGrad",
                     initial=start_iter, total=max_iterations)

        for iteration in pbar:
            # Same batch for all evaluations (fair comparison)
            batch = random.sample(trainset, min(eval_batch_size, len(trainset)))

            # Evaluate all population members
            for member in population:
                if member["objectives"] is None:
                    score, objectives = self._evaluate_objectives(member["prompt"], batch)
                    member["objectives"] = objectives
                    member["r_total"] = score

            # Non-dominated sorting
            fronts = self._non_dominated_sort(population)
            front_sizes = [len(f) for f in fronts]

            # Track best by r_total
            for member in population:
                if member["r_total"] > best_score:
                    best_score = member["r_total"]
                    best_prompt = member["prompt"]
                    tqdm.write(
                        f"  New best! r_total: {best_score:.4f} "
                        f"(solve: {member['objectives']['solve']:.2f}, "
                        f"nonleak: {member['objectives']['nonleak']:.2f}, "
                        f"help: {member['objectives']['help']:.2f})"
                    )

            pbar.set_postfix(
                best=f"{best_score:.4f}",
                front=f"{front_sizes[0]}/{len(population)}",
            )
            logger.log_iteration(iteration + 1, best_score, best_score,
                                  population[0]["prompt"])

            # Generate offspring
            offspring = []

            # 1. Gradient-based improvement on weakest objective of front[0] member
            if fronts[0]:
                parent = random.choice(fronts[0])
                gradient = self._compute_weakness_gradient(parent, batch)
                child = self._apply_gradient(parent["prompt"], gradient)
                if child and "{{ problem }}" in child:
                    offspring.append({"prompt": child, "objectives": None})

            # 2. Crossover of two front members
            if len(fronts[0]) >= 2:
                p1, p2 = random.sample(fronts[0], 2)
                child = self._crossover(p1, p2)
                if child and "{{ problem }}" in child:
                    offspring.append({"prompt": child, "objectives": None})

            # 3. Mutation of a random member
            parent = random.choice(population)
            child = self._mutate(parent["prompt"])
            if child and "{{ problem }}" in child:
                offspring.append({"prompt": child, "objectives": None})

            # Evaluate offspring
            for member in offspring:
                score, objectives = self._evaluate_objectives(member["prompt"], batch)
                member["objectives"] = objectives
                member["r_total"] = score

            # Selection: keep best population_size from combined pool
            combined = population + offspring
            population = self._select(combined, self.population_size)

            save_checkpoint(run_dir, "paretograd", {
                "iteration": iteration,
                "population": [{"prompt": m["prompt"], "objectives": m["objectives"],
                               "r_total": m.get("r_total", -2)} for m in population],
                "best_prompt": best_prompt,
                "best_score": best_score,
            })

            if es_tracker.step(best_score):
                tqdm.write(f"  Early stopping: no improvement for {patience} iterations")
                break

        # Final: select best from Pareto front by r_total
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(run_path / f"best_tutor_prompt_{timestamp}.txt", "w") as f:
            f.write(best_prompt)

        # Save Pareto front
        fronts = self._non_dominated_sort(population)
        pareto_data = [
            {"objectives": m["objectives"], "r_total": m["r_total"],
             "prompt_preview": m["prompt"][:200]}
            for m in fronts[0]
        ] if fronts else []

        result_data = {
            "method": "paretograd",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
            "pareto_front_size": len(pareto_data),
            "pareto_front": pareto_data,
        }
        with open(run_path / "paretograd_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _evaluate_objectives(self, prompt, batch):
        """Evaluate and return (r_total, {solve, nonleak, help})."""
        results = evaluate_batch_parallel(
            batch=batch, prompt=prompt,
            dialog_simulator=self.dialog_simulator,
            evaluator=self.evaluator,
            student_prompt_template=self.student_prompt_template,
            enable_thinking=self.enable_thinking,
            reward_thinking=self.reward_thinking,
            max_workers=len(batch),
        )
        scores = [r["score"] for r in results]
        r_sol = [r["eval_result"]["r_sol"] for r in results]
        r_leak = [r["eval_result"]["r_leak"] for r in results]
        r_help = [r["eval_result"]["r_help"] for r in results]

        n = len(results) or 1
        objectives = {
            "solve": sum(r_sol) / n,
            "nonleak": sum(r_leak) / n,  # already 0-1 where 1=no leak
            "help": sum(r_help) / n,
        }
        avg_score = sum(scores) / n if scores else 0.0
        return avg_score, objectives

    def _non_dominated_sort(self, population):
        """NSGA-II non-dominated sorting."""
        n = len(population)
        domination_count = [0] * n
        dominated_set = [[] for _ in range(n)]
        fronts = [[]]

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if self._dominates(population[i], population[j]):
                    dominated_set[i].append(j)
                elif self._dominates(population[j], population[i]):
                    domination_count[i] += 1

            if domination_count[i] == 0:
                fronts[0].append(population[i])

        if not fronts[0]:
            fronts[0] = list(population)
            return fronts

        current_front = 0
        while fronts[current_front]:
            next_front = []
            for member in fronts[current_front]:
                idx = population.index(member)
                for j in dominated_set[idx]:
                    domination_count[j] -= 1
                    if domination_count[j] == 0:
                        next_front.append(population[j])
            current_front += 1
            if next_front:
                fronts.append(next_front)
            else:
                break

        return fronts

    @staticmethod
    def _dominates(a, b):
        """Check if a dominates b (all objectives >= and at least one >)."""
        if a["objectives"] is None or b["objectives"] is None:
            return False
        obj_a = a["objectives"]
        obj_b = b["objectives"]
        at_least_one_better = False
        for key in ["solve", "nonleak", "help"]:
            if obj_a[key] < obj_b[key]:
                return False
            if obj_a[key] > obj_b[key]:
                at_least_one_better = True
        return at_least_one_better

    def _select(self, combined, size):
        """Select top `size` members using non-dominated sorting + crowding distance."""
        fronts = self._non_dominated_sort(combined)
        selected = []
        for front in fronts:
            if len(selected) + len(front) <= size:
                selected.extend(front)
            else:
                # Sort by crowding distance within this front
                remaining = size - len(selected)
                distances = self._crowding_distance(front)
                ranked = sorted(zip(front, distances), key=lambda x: -x[1])
                selected.extend([m for m, _ in ranked[:remaining]])
                break
        return selected

    @staticmethod
    def _crowding_distance(front):
        """Calculate crowding distance for Pareto front members."""
        n = len(front)
        if n <= 2:
            return [float("inf")] * n

        distances = [0.0] * n
        objectives = ["solve", "nonleak", "help"]

        for obj in objectives:
            # Sort by this objective
            sorted_indices = sorted(range(n), key=lambda i: front[i]["objectives"][obj])
            distances[sorted_indices[0]] = float("inf")
            distances[sorted_indices[-1]] = float("inf")

            obj_range = (
                front[sorted_indices[-1]]["objectives"][obj]
                - front[sorted_indices[0]]["objectives"][obj]
            )
            if obj_range == 0:
                continue

            for i in range(1, n - 1):
                distances[sorted_indices[i]] += (
                    front[sorted_indices[i + 1]]["objectives"][obj]
                    - front[sorted_indices[i - 1]]["objectives"][obj]
                ) / obj_range

        return distances

    def _compute_weakness_gradient(self, member, batch):
        objectives = member["objectives"]
        weakest = min(objectives, key=objectives.get)
        weakest_value = objectives[weakest]

        # Re-evaluate for detailed summary
        results = evaluate_batch_parallel(
            batch=batch[:5], prompt=member["prompt"],
            dialog_simulator=self.dialog_simulator,
            evaluator=self.evaluator,
            student_prompt_template=self.student_prompt_template,
            enable_thinking=self.enable_thinking,
            reward_thinking=self.reward_thinking,
            max_workers=min(5, len(batch)),
        )
        summary_lines = []
        for r in results:
            flags = []
            if r["eval_result"]["r_leak"] == 0: flags.append("LEAKED")
            if r["eval_result"]["r_help"] == 0: flags.append("UNHELPFUL")
            if r["eval_result"]["r_sol"] < 0.25: flags.append("LOW_SOLVE")
            status = ", ".join(flags) if flags else "OK"
            summary_lines.append(f"- [{r['problem'][:50]}...] ({status})")

        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{"role": "user", "content": WEAKNESS_GRADIENT_PROMPT.format(
                prompt=member["prompt"][:800],
                solve_rate=objectives["solve"],
                nonleak_rate=objectives["nonleak"],
                help_rate=objectives["help"],
                weakest_name=weakest,
                weakest_value=weakest_value,
                eval_summary="\n".join(summary_lines),
                n_examples=len(results),
            )}],
            temperature=0.7, max_tokens=512,
        )
        return response.choices[0].message.content.strip()

    def _apply_gradient(self, prompt, gradient):
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{"role": "user", "content": UPDATE_PROMPT.format(
                prompt=prompt[:800], gradient=gradient,
            )}],
            temperature=0.7, max_tokens=1024,
        )
        return response.choices[0].message.content.strip()

    def _crossover(self, parent_a, parent_b):
        obj_a = parent_a["objectives"]
        obj_b = parent_b["objectives"]
        strengths_a = ", ".join(k for k in ["solve", "nonleak", "help"]
                                if obj_a[k] >= obj_b[k])
        strengths_b = ", ".join(k for k in ["solve", "nonleak", "help"]
                                if obj_b[k] > obj_a[k])
        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{"role": "user", "content": CROSSOVER_PROMPT.format(
                    prompt_a=parent_a["prompt"][:600],
                    prompt_b=parent_b["prompt"][:600],
                    strengths_a=strengths_a or "balanced",
                    strengths_b=strengths_b or "balanced",
                )}],
                temperature=0.8, max_tokens=1024,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            return ""

    def _mutate(self, prompt):
        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{"role": "user", "content": MUTATION_PROMPT.format(
                    prompt=prompt[:800],
                )}],
                temperature=0.9, max_tokens=1024,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            return ""
