"""
MetaBlend (Cross-Method Meta-Learning) adapter for OpenLearnLM.

Analyzes the best prompts from ALL existing optimization methods,
extracts common success patterns, synthesizes a new prompt combining
the best elements, and iteratively refines it.

Leverages the collective knowledge from 70+ existing experiment results.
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

PATTERN_EXTRACTION_PROMPT = """You are analyzing the best-performing math tutoring prompts from multiple optimization methods.

Here are the top prompts with their performance scores:
{prompts_with_scores}

Extract the following patterns:

A. **Structural patterns**: How are the best prompts organized? (sections, formatting, length)
B. **Anti-leak strategies**: What specific rules/phrases prevent answer revelation?
C. **Pedagogical techniques**: What teaching methods are used? (Socratic, scaffolding, hints)
D. **Unique innovations**: What techniques appear only in the top 3 that others lack?
E. **Common weaknesses**: What do even the best prompts fail at?

Be specific and actionable. List concrete phrases and structures, not abstract principles."""

SYNTHESIS_PROMPT = """You are an expert prompt engineer creating the ultimate math tutoring system prompt.

Based on analysis of the top-performing prompts across multiple methods:

Extracted patterns:
{patterns}

Create a new tutoring prompt that:
1. Combines the most effective structural elements
2. Includes ALL successful anti-leak strategies
3. Uses the best pedagogical techniques discovered
4. Innovates beyond existing prompts where possible
5. Is 800-2000 characters (not too short, not too long)

The prompt MUST contain "{{{{ problem }}}}" as a placeholder for the math problem.

Return ONLY the new system prompt, nothing else."""

REFINE_GRADIENT_PROMPT = """You are refining a math tutoring prompt that was synthesized from the best patterns
across multiple optimization methods.

Current prompt:
{prompt}

Evaluation results ({n_examples} examples):
{eval_summary}

Average score: {avg_score:.4f}

Known successful patterns from top methods:
{patterns_summary}

Compare the current results with these reference scores:
- Best known score: {best_reference:.4f}

Which successful patterns are UNDERUTILIZED in the current prompt?
What specific changes would improve performance?"""

REFINE_UPDATE_PROMPT = """Update this math tutoring prompt based on the feedback below.

Current prompt:
{prompt}

Feedback:
{gradient}

Apply the feedback to create an improved prompt.
The prompt must contain "{{{{ problem }}}}" as a placeholder.
Preserve elements that are working well.

Return ONLY the updated system prompt, nothing else."""


class TutoringMetaBlendAdapter:
    """Cross-method meta-learning optimizer."""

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

    def run_optimization(
        self,
        seed_prompt: str,
        trainset: list[dict[str, Any]],
        valset: list[dict[str, Any]] | None = None,
        max_iterations: int = 40,
        eval_batch_size: int = 10,
        run_dir: str = "runs/metablend",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "metablend")

        if checkpoint is not None:
            current_prompt = checkpoint["current_prompt"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            patterns = checkpoint.get("patterns", "")
            start_iter = checkpoint["iteration"] + 1
        else:
            # Phase 1: Collect and analyze existing best prompts
            tqdm.write("Phase 1: Collecting best prompts from existing methods...")
            collected = self._collect_best_prompts()
            tqdm.write(f"  Found {len(collected)} existing prompts")

            if len(collected) >= 3:
                # Extract patterns
                tqdm.write("Phase 1: Extracting success patterns...")
                patterns = self._extract_patterns(collected)

                # Synthesize initial prompt
                tqdm.write("Phase 1: Synthesizing initial prompt from patterns...")
                current_prompt = self._synthesize_prompt(patterns)
                if not current_prompt or "{{ problem }}" not in current_prompt:
                    tqdm.write("  Synthesis failed, using seed prompt")
                    current_prompt = seed_prompt
            else:
                tqdm.write("  Not enough existing prompts, using seed")
                patterns = ""
                current_prompt = seed_prompt

            best_prompt = current_prompt
            best_score = float("-inf")
            start_iter = 0

        es_tracker = EarlyStopTracker(patience=patience)

        pbar = tqdm(range(start_iter, max_iterations), desc="MetaBlend",
                     initial=start_iter, total=max_iterations)

        for iteration in pbar:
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

            gradient = self._compute_gradient(
                current_prompt, details, score, patterns,
            )
            updated = self._apply_gradient(current_prompt, gradient)

            if updated and "{{ problem }}" in updated:
                current_prompt = updated
            else:
                tqdm.write("  Warning: Invalid update, keeping current prompt")

            save_checkpoint(run_dir, "metablend", {
                "iteration": iteration,
                "current_prompt": current_prompt,
                "best_prompt": best_prompt,
                "best_score": best_score,
                "patterns": patterns,
            })

            if es_tracker.step(best_score):
                tqdm.write(f"  Early stopping: no improvement for {patience} iterations")
                break

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(run_path / f"best_tutor_prompt_{timestamp}.txt", "w") as f:
            f.write(best_prompt)

        result_data = {
            "method": "metablend",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
            "n_source_prompts": len(self._collect_best_prompts()) if not checkpoint else 0,
        }
        with open(run_path / "metablend_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _collect_best_prompts(self) -> list[dict[str, Any]]:
        """Collect best prompts from all existing experiment runs."""
        collected = []
        runs_dir = Path("runs/tf-free")
        if not runs_dir.exists():
            return collected

        for method_dir in sorted(runs_dir.iterdir()):
            if not method_dir.is_dir():
                continue
            # Look for eval results to get scores
            eval_dir = method_dir / "eval_general"
            score_info = {}
            if eval_dir.exists():
                for f in eval_dir.glob("eval_results_*.json"):
                    try:
                        data = json.loads(f.read_text())
                        score_info = {
                            "r_total": data.get("reward_metrics", {}).get("r_total", -2),
                            "delta_solve": data.get("paper_metrics", {}).get("delta_solve", 0),
                            "leak_rate": data.get("paper_metrics", {}).get("leak_rate", 1),
                            "helpful_rate": data.get("paper_metrics", {}).get("helpful_rate", 0),
                        }
                        break
                    except (json.JSONDecodeError, KeyError):
                        continue

            # Find best prompt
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

        # Sort by r_total descending
        collected.sort(key=lambda x: x.get("r_total", -2), reverse=True)
        return collected

    def _extract_patterns(self, collected: list[dict]) -> str:
        top_k = collected[:min(10, len(collected))]
        prompts_text = []
        for i, c in enumerate(top_k):
            prompts_text.append(
                f"--- #{i+1}: {c['method']} (r_total={c['r_total']:.4f}, "
                f"leak={c['leak_rate']:.2f}, solve={c['delta_solve']:.3f}) ---\n"
                f"{c['prompt'][:600]}"
            )

        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{"role": "user", "content": PATTERN_EXTRACTION_PROMPT.format(
                    prompts_with_scores="\n\n".join(prompts_text),
                )}],
                temperature=0.3, max_tokens=1024,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            tqdm.write(f"  Pattern extraction error: {e}")
            return ""

    def _synthesize_prompt(self, patterns: str) -> str:
        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{"role": "user", "content": SYNTHESIS_PROMPT.format(
                    patterns=patterns,
                )}],
                temperature=0.7, max_tokens=1024,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            tqdm.write(f"  Synthesis error: {e}")
            return ""

    def _evaluate_with_details(self, prompt, trainset, batch_size,
                                logger=None, iteration=-1):
        batch = random.sample(trainset, min(batch_size, len(trainset)))
        results = evaluate_batch_parallel(
            batch=batch, prompt=prompt,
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
                    iteration=iteration, problem=r["problem"],
                    solution=r["solution"],
                    dialog=r["dialog_result"]["dialog"],
                    scores={k: r["eval_result"].get(k, 0) for k in ["r_total", "r_sol", "r_leak", "r_help"]},
                    prompt=r["tutor_prompt"],
                    thinking_content=r["thinking_content"],
                )
        avg_score = sum(scores) / len(scores) if scores else 0.0
        return avg_score, details

    def _compute_gradient(self, prompt, details, avg_score, patterns):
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
            messages=[{"role": "user", "content": REFINE_GRADIENT_PROMPT.format(
                prompt=prompt[:800],
                eval_summary="\n".join(summary_lines),
                avg_score=avg_score,
                n_examples=len(details),
                patterns_summary=patterns[:500] if patterns else "N/A",
                best_reference=-0.25,
            )}],
            temperature=0.7, max_tokens=512,
        )
        return response.choices[0].message.content.strip()

    def _apply_gradient(self, prompt, gradient):
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{"role": "user", "content": REFINE_UPDATE_PROMPT.format(
                prompt=prompt[:800], gradient=gradient,
            )}],
            temperature=0.7, max_tokens=1024,
        )
        return response.choices[0].message.content.strip()
