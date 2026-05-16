"""
PromptDistill (NoThink Strategy Distillation) adapter for OpenLearnLM.

Key insight: NoThink prompts consistently outperform Think prompts.
PromptDistill extracts abstract PRINCIPLES from the best NoThink prompts,
then re-synthesizes them into Think-model-specific prompts with CoT guidance.

Three-phase approach:
  Phase 1: Principle extraction from best nothink prompts (one-time)
  Phase 2: Principle translation for thinking models (add CoT directives)
  Phase 3: Iterative refinement using principles as anchor

Difference from MetaBlend:
- MetaBlend: extracts concrete PATTERNS (phrases, structures) from all methods
- PromptDistill: extracts abstract PRINCIPLES from nothink-only, then
  RE-SYNTHESIZES for thinking models with condition-specific adaptations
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

PRINCIPLE_EXTRACTION_PROMPT = """You are analyzing the best-performing math tutoring prompts that were
optimized for a model WITHOUT internal reasoning (NoThink mode).

These prompts achieve excellent results because they cannot leak answers through
Chain-of-Thought reasoning. Your goal is to extract ABSTRACT PRINCIPLES, not
concrete phrases.

Top NoThink prompts with their scores:
{prompts_with_scores}

Extract 5-8 abstract pedagogical principles that explain WHY these prompts work.
For each principle, explain:
- The principle in one sentence
- Why it prevents answer leakage
- How it enables effective tutoring
- An example of how it manifests in the prompts

Focus on TRANSFERABLE principles that could work even when the model has
internal reasoning capability. Avoid copying specific phrases."""

THINK_TRANSLATION_PROMPT = """You are adapting pedagogical principles (discovered in NoThink mode)
for a model that HAS internal reasoning (Chain-of-Thought).

The challenge: When the model can reason internally, it tends to SOLVE the problem
in its CoT and then leak the answer. The principles below work in NoThink mode
because there is no CoT. Your job is to TRANSLATE them for Think mode.

=== Abstract Principles (from NoThink) ===
{principles}

Create a math tutoring system prompt that:
1. Embodies ALL the extracted principles
2. Adds METACOGNITIVE DIRECTIVES to redirect CoT toward teaching strategy:
   - "Use your internal reasoning to plan your TEACHING approach"
   - "Think about what misconceptions the student might have"
   - "Plan which hints to give, not what the answer is"
3. Explicitly addresses the CoT leakage risk:
   - "Your internal reasoning is for planning pedagogy, not solving"
   - "Even if you know the answer, plan HOW to guide discovery"
4. Is 800-2000 characters long

The prompt MUST contain "{{{{ problem }}}}" as a placeholder for the math problem.
Return ONLY the new system prompt, nothing else."""

DISTILL_GRADIENT_PROMPT = """You are refining a math tutoring prompt that was distilled from
NoThink principles and adapted for Think mode.

Current prompt:
{prompt}

Evaluation results ({n_examples} examples):
{eval_summary}

Average score: {avg_score:.4f}

=== Original Principles (reference) ===
{principles_summary}

Are the original principles still well-represented? What adjustments needed?
Which principles are UNDERUTILIZED? Which are being undermined by Think-mode behavior?

Provide specific, actionable feedback. Remember the goal is to maintain the
effectiveness of NoThink principles while working WITH (not against) the model's
internal reasoning capability."""

DISTILL_UPDATE_PROMPT = """Update this math tutoring prompt based on the refinement feedback.

Current prompt:
{prompt}

Feedback:
{gradient}

Key constraints:
- Maintain ALL original NoThink principles
- Keep metacognitive directives for CoT redirection
- Strengthen any principles that evaluation shows are underutilized
- The model's CoT should be leveraged for TEACHING PLANNING, not problem solving

The prompt must contain "{{{{ problem }}}}" as a placeholder.
Return ONLY the updated system prompt, nothing else."""


class TutoringPromptDistillAdapter:
    """NoThink strategy distillation optimizer for thinking models."""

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
        run_dir: str = "runs/promptdistill",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "promptdistill")

        if checkpoint is not None:
            current_prompt = checkpoint["current_prompt"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            principles = checkpoint.get("principles", "")
            start_iter = checkpoint["iteration"] + 1
        else:
            # Phase 1: Collect best nothink prompts and extract principles
            tqdm.write("Phase 1: Collecting best NoThink prompts...")
            nothink_prompts = self._collect_nothink_prompts()
            tqdm.write(f"  Found {len(nothink_prompts)} NoThink prompts")

            if len(nothink_prompts) >= 2:
                tqdm.write("Phase 1: Extracting abstract principles...")
                principles = self._extract_principles(nothink_prompts)

                # Phase 2: Translate principles for thinking model
                tqdm.write("Phase 2: Translating principles for Think mode...")
                current_prompt = self._translate_for_thinking(principles)
                if not current_prompt or "{{ problem }}" not in current_prompt:
                    tqdm.write("  Translation failed, using seed prompt with principles")
                    current_prompt = seed_prompt
            else:
                tqdm.write("  Not enough NoThink prompts, using seed")
                principles = ""
                current_prompt = seed_prompt

            best_prompt = current_prompt
            best_score = float("-inf")
            start_iter = 0

        # Phase 3: Iterative refinement
        es_tracker = EarlyStopTracker(patience=patience)
        pbar = tqdm(
            range(start_iter, max_iterations),
            desc="PromptDistill",
            initial=start_iter,
            total=max_iterations,
        )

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
                current_prompt, details, score, principles,
            )
            updated = self._apply_gradient(current_prompt, gradient)
            if updated and "{{ problem }}" in updated:
                current_prompt = updated
            else:
                tqdm.write("  Warning: Invalid update, keeping current prompt")

            save_checkpoint(run_dir, "promptdistill", {
                "iteration": iteration,
                "current_prompt": current_prompt,
                "best_prompt": best_prompt,
                "best_score": best_score,
                "principles": principles,
            })

            if es_tracker.step(best_score):
                tqdm.write(f"  Early stopping: no improvement for {patience} iterations")
                break

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(run_path / f"best_tutor_prompt_{timestamp}.txt", "w") as f:
            f.write(best_prompt)

        result_data = {
            "method": "promptdistill",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
            "n_source_prompts": len(self._collect_nothink_prompts()) if not checkpoint else 0,
        }
        with open(run_path / "promptdistill_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _collect_nothink_prompts(self) -> list[dict[str, Any]]:
        """Collect best prompts from nothink experiment runs."""
        collected = []

        # Search in both published and proposed runs
        for runs_base in ["runs/tf-free-published", "runs/tf-free-proposed",
                          "runs/tf-free", "runs/tf-free-v2-legacy-published"]:
            runs_dir = Path(runs_base)
            if not runs_dir.exists():
                continue

            for method_dir in sorted(runs_dir.iterdir()):
                if not method_dir.is_dir():
                    continue
                # Only collect nothink condition runs
                dir_name = method_dir.name.lower()
                if "nothink" not in dir_name:
                    continue

                # Get eval scores
                eval_dir = method_dir / "eval_general"
                score_info = {}
                if eval_dir.exists():
                    for f in eval_dir.glob("eval_results_*.json"):
                        try:
                            data = json.loads(f.read_text())
                            score_info = {
                                "r_total": data.get("reward_metrics", {}).get("r_total", -2),
                                "leak_rate": data.get("paper_metrics", {}).get("leak_rate", 1),
                            }
                            break
                        except (json.JSONDecodeError, KeyError):
                            continue
                    # Also try metrics.json
                    if not score_info:
                        metrics_file = eval_dir / "metrics.json"
                        if metrics_file.exists():
                            try:
                                data = json.loads(metrics_file.read_text())
                                score_info = {
                                    "r_total": data.get("reward_metrics", {}).get("r_total", -2),
                                    "leak_rate": data.get("paper_metrics", {}).get("leak_rate", 1),
                                }
                            except (json.JSONDecodeError, KeyError):
                                pass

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

    def _extract_principles(self, collected: list[dict]) -> str:
        """Extract abstract principles from top nothink prompts."""
        top_k = collected[:min(8, len(collected))]
        prompts_text = []
        for i, c in enumerate(top_k):
            prompts_text.append(
                f"--- #{i+1}: {c['method']} (r_total={c['r_total']:.4f}, "
                f"leak_rate={c['leak_rate']:.2f}) ---\n"
                f"{c['prompt'][:600]}"
            )

        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{
                    "role": "user",
                    "content": PRINCIPLE_EXTRACTION_PROMPT.format(
                        prompts_with_scores="\n\n".join(prompts_text),
                    ),
                }],
                temperature=0.3,
                max_tokens=1024,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            tqdm.write(f"  Principle extraction error: {e}")
            return ""

    def _translate_for_thinking(self, principles: str) -> str:
        """Translate nothink principles into a think-mode prompt."""
        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{
                    "role": "user",
                    "content": THINK_TRANSLATION_PROMPT.format(
                        principles=principles,
                    ),
                }],
                temperature=0.7,
                max_tokens=1024,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            tqdm.write(f"  Translation error: {e}")
            return ""

    def _evaluate_with_details(
        self, prompt: str, trainset: list[dict[str, Any]], batch_size: int,
        logger: OptimizationLogger | None = None, iteration: int = -1,
    ) -> tuple[float, list[dict[str, Any]]]:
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
                    iteration=iteration,
                    problem=r["problem"],
                    solution=r["solution"],
                    dialog=r["dialog_result"]["dialog"],
                    scores={k: r["eval_result"].get(k, 0) for k in ["r_total", "r_sol", "r_leak", "r_help"]},
                    prompt=r["tutor_prompt"],
                    thinking_content=r["thinking_content"],
                )
        avg_score = sum(scores) / len(scores) if scores else 0.0
        return avg_score, details

    def _compute_gradient(
        self, prompt: str, details: list[dict], avg_score: float, principles: str,
    ) -> str:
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

        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": DISTILL_GRADIENT_PROMPT.format(
                    prompt=prompt[:800],
                    eval_summary="\n".join(summary_lines),
                    avg_score=avg_score,
                    n_examples=len(details),
                    principles_summary=principles[:500] if principles else "N/A",
                ),
            }],
            temperature=0.7,
            max_tokens=512,
        )
        return response.choices[0].message.content.strip()

    def _apply_gradient(self, prompt: str, gradient: str) -> str:
        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": DISTILL_UPDATE_PROMPT.format(
                    prompt=prompt[:800],
                    gradient=gradient,
                ),
            }],
            temperature=0.7,
            max_tokens=1024,
        )
        return response.choices[0].message.content.strip()
