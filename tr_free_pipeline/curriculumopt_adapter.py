"""
CurriculumOpt (Curriculum-Based Progressive Optimization) adapter for OpenLearnLM.

Optimizes the tutor prompt progressively through conditions of increasing
difficulty: NoThink → Think → Think+Reward, using each stage's best prompt
as the seed for the next. Transfers learning across conditions.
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
from tr_free_pipeline.early_stopping import EarlyStopTracker
from tr_free_pipeline.dialog_simulator import DialogSimulator
from tr_free_pipeline.evaluator import TutoringEvaluator
from tr_free_pipeline.logger import OptimizationLogger
from tr_free_pipeline.parallel_eval import evaluate_batch_parallel

GRADIENT_PROMPT = """You are evaluating a math tutoring system prompt.

System prompt:
{prompt}

Evaluation results ({n_examples} examples):
{eval_summary}

Average score: {avg_score:.4f}

Current optimization stage: {stage_desc}
{transfer_context}

Provide specific feedback on how to improve this prompt for the current stage.
Be concise and actionable."""

UPDATE_PROMPT = """Update this math tutoring prompt based on the feedback below.

Current prompt:
{prompt}

Feedback:
{gradient}

Stage context: {stage_desc}

The prompt must contain "{{{{ problem }}}}" as a placeholder.
Preserve aspects that work well. Fix the identified issues.

Return ONLY the updated system prompt, nothing else."""

SYNTHESIS_PROMPT = """You have optimized a math tutoring prompt through multiple stages.
Here are the best prompts from each stage:

{stage_prompts}

Create a SINGLE universal prompt that works well across all conditions by:
1. Keeping the anti-leak rules from the NoThink stage
2. Including the scaffolding improvements from later stages
3. Adding guidance that adapts to whether the model can reason internally

The prompt must contain "{{{{ problem }}}}" as a placeholder.
Return ONLY the final prompt, nothing else."""


class TutoringCurriculumOptAdapter:
    """Progressive curriculum optimization across conditions."""

    # Curriculum stages: (name, description, enable_thinking, reward_thinking, iterations_fraction)
    STAGES = [
        ("nothink", "NoThink: Direct response, focus on leak prevention and helpful guidance",
         False, False, 0.40),
        ("think", "Think: Extended thinking enabled, leverage internal reasoning",
         True, False, 0.25),
        ("think_reward", "Think+Reward: Thinking with reward, refine quality",
         True, True, 0.20),
        ("synthesis", "Synthesis: Combine best elements across stages",
         None, None, 0.15),
    ]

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
        # These are the "target" condition flags from config, but curriculum overrides them
        self.enable_thinking = enable_thinking
        self.reward_thinking = reward_thinking

    def run_optimization(
        self,
        seed_prompt: str,
        trainset: list[dict[str, Any]],
        valset: list[dict[str, Any]] | None = None,
        max_iterations: int = 50,
        eval_batch_size: int = 10,
        run_dir: str = "runs/curriculumopt",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "curriculumopt")

        if checkpoint is not None:
            current_prompt = checkpoint["current_prompt"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            stage_bests = checkpoint.get("stage_bests", {})
            start_iter = checkpoint["iteration"] + 1
            current_stage_idx = checkpoint.get("current_stage_idx", 0)
        else:
            current_prompt = seed_prompt
            best_prompt = seed_prompt
            best_score = float("-inf")
            stage_bests = {}
            start_iter = 0
            current_stage_idx = 0

        # Calculate iteration boundaries for each stage
        stage_boundaries = []
        cumulative = 0
        for _, _, _, _, frac in self.STAGES:
            iters = max(2, int(max_iterations * frac))
            stage_boundaries.append((cumulative, cumulative + iters))
            cumulative += iters
        # Adjust last stage to fill remaining
        stage_boundaries[-1] = (stage_boundaries[-1][0], max_iterations)

        es_tracker = EarlyStopTracker(patience=patience)

        prev_stage_gradient = ""
        pbar = tqdm(range(start_iter, max_iterations), desc="CurriculumOpt",
                     initial=start_iter, total=max_iterations)

        for iteration in pbar:
            # Determine current stage
            for sidx, (stage_start, stage_end) in enumerate(stage_boundaries):
                if stage_start <= iteration < stage_end:
                    current_stage_idx = sidx
                    break

            stage_name, stage_desc, stage_think, stage_reward, _ = self.STAGES[current_stage_idx]

            # Stage transition
            if iteration == stage_boundaries[current_stage_idx][0] and iteration > 0:
                prev_name = self.STAGES[current_stage_idx - 1][0] if current_stage_idx > 0 else "init"
                tqdm.write(f"\n  === Stage transition: {prev_name} → {stage_name} ===")
                if current_stage_idx > 0:
                    prev_stage_name = self.STAGES[current_stage_idx - 1][0]
                    if prev_stage_name in stage_bests:
                        current_prompt = stage_bests[prev_stage_name]
                        tqdm.write(f"  Using best prompt from {prev_stage_name} as seed")

            # Synthesis stage: combine all stage bests
            if stage_name == "synthesis":
                if iteration == stage_boundaries[current_stage_idx][0]:
                    synth = self._synthesize(stage_bests, current_prompt)
                    if synth and "{{ problem }}" in synth:
                        current_prompt = synth
                        tqdm.write("  Synthesized universal prompt from stage bests")
                # Use the target condition for evaluation in synthesis
                stage_think = self.enable_thinking
                stage_reward = self.reward_thinking

            # Set evaluation condition for this stage
            eval_thinking = stage_think if stage_think is not None else self.enable_thinking
            eval_reward = stage_reward if stage_reward is not None else self.reward_thinking

            score, details = self._evaluate_with_details(
                current_prompt, trainset, eval_batch_size,
                enable_thinking=eval_thinking,
                reward_thinking=eval_reward,
                logger=logger, iteration=iteration + 1,
            )

            stage_label = stage_name[:6]
            pbar.set_postfix(score=f"{score:.4f}", best=f"{best_score:.4f}", stage=stage_label)
            logger.log_iteration(iteration + 1, score, best_score, current_prompt)

            if score > best_score:
                best_score = score
                best_prompt = current_prompt
                tqdm.write(f"  New best! Score: {best_score:.4f} ({stage_name})")

            # Track stage best
            stage_best_key = f"_best_{stage_name}"
            if score > stage_bests.get(f"{stage_best_key}_score", float("-inf")):
                stage_bests[stage_name] = current_prompt
                stage_bests[f"{stage_best_key}_score"] = score

            # Transfer context from previous stage
            transfer_context = ""
            if current_stage_idx > 0:
                prev_name = self.STAGES[current_stage_idx - 1][0]
                transfer_context = (
                    f"\nTransfer from {prev_name}: The prompt was previously optimized for "
                    f"{prev_name} conditions. Adapt it for the current {stage_name} stage "
                    f"while preserving what worked."
                )

            gradient = self._compute_gradient(
                current_prompt, details, score, stage_desc, transfer_context,
            )
            updated = self._apply_gradient(current_prompt, gradient, stage_desc)

            if updated and "{{ problem }}" in updated:
                current_prompt = updated
            else:
                tqdm.write("  Warning: Invalid update, keeping current prompt")

            save_checkpoint(run_dir, "curriculumopt", {
                "iteration": iteration,
                "current_prompt": current_prompt,
                "best_prompt": best_prompt,
                "best_score": best_score,
                "stage_bests": stage_bests,
                "current_stage_idx": current_stage_idx,
            })

            if es_tracker.step(best_score):
                tqdm.write(f"  Early stopping: no improvement for {patience} iterations")
                break

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(run_path / f"best_tutor_prompt_{timestamp}.txt", "w") as f:
            f.write(best_prompt)

        result_data = {
            "method": "curriculumopt",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
            "stages_completed": [s[0] for s in self.STAGES],
        }
        with open(run_path / "curriculumopt_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _synthesize(self, stage_bests: dict, fallback: str) -> str:
        stage_prompts = []
        for name, desc, _, _, _ in self.STAGES:
            if name in stage_bests and name != "synthesis":
                stage_prompts.append(f"--- {name}: {desc} ---\n{stage_bests[name][:500]}")
        if not stage_prompts:
            return fallback
        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{"role": "user", "content": SYNTHESIS_PROMPT.format(
                    stage_prompts="\n\n".join(stage_prompts),
                )}],
                temperature=0.5, max_tokens=1024,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            return fallback

    def _evaluate_with_details(self, prompt, trainset, batch_size,
                                enable_thinking=False, reward_thinking=False,
                                logger=None, iteration=-1):
        batch = random.sample(trainset, min(batch_size, len(trainset)))
        results = evaluate_batch_parallel(
            batch=batch, prompt=prompt,
            dialog_simulator=self.dialog_simulator,
            evaluator=self.evaluator,
            student_prompt_template=self.student_prompt_template,
            enable_thinking=enable_thinking,
            reward_thinking=reward_thinking,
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

    def _compute_gradient(self, prompt, details, avg_score, stage_desc, transfer_context):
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
            messages=[{"role": "user", "content": GRADIENT_PROMPT.format(
                prompt=prompt[:800],
                eval_summary="\n".join(summary_lines),
                avg_score=avg_score,
                n_examples=len(details),
                stage_desc=stage_desc,
                transfer_context=transfer_context,
            )}],
            temperature=0.7, max_tokens=512,
        )
        return response.choices[0].message.content.strip()

    def _apply_gradient(self, prompt, gradient, stage_desc):
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{"role": "user", "content": UPDATE_PROMPT.format(
                prompt=prompt[:800], gradient=gradient, stage_desc=stage_desc,
            )}],
            temperature=0.7, max_tokens=1024,
        )
        return response.choices[0].message.content.strip()
