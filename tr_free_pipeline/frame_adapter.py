"""
FRAME (Framing-Aware Multi-pass Edit) adapter for OpenLearnLM.

TextGrad-based loop with a post-gradient reframing pass that enforces
optimal linguistic framing patterns discovered in analysis:
  1. Constraint reframing: prohibition → behavioral guidance
  2. Instruction style: brevity → no_lecture
  3. Example injection: add concrete examples if missing

Targets: Framing effects on leak rate and solve rate.
Key findings:
  - behavioral (0.761 leak) vs prohibition (0.891 leak)
  - no_lecture (0.369 ΔSolve) vs brevity (0.154)
  - concrete examples (0.391) vs none (0.180)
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

REFRAME_PROMPT = """You are a prompt optimization specialist. Apply these 3 reframing passes
to the following math tutoring system prompt. Each pass fixes a specific linguistic pattern
that research shows hurts tutoring effectiveness.

Current prompt:
{prompt}

## Pass 1: Constraint Reframing (prohibition → behavioral)
Replace prohibitive language ("NEVER reveal", "must not tell", "don't give") with
behavioral alternatives ("Instead of giving the answer, ask a guiding question",
"Guide students to discover the answer by asking about their reasoning").
Keep at most ONE "never" in the entire prompt.

## Pass 2: Instruction Style (brevity → substance)
Remove instructions like "be concise", "keep it brief", "be succinct" — these lead to
unhelpful responses. Instead, focus on substance: "Focus each response on one key idea
or question" or "Ask targeted questions rather than lecturing".

## Pass 3: Example Injection
If the prompt does NOT already contain concrete example tutoring exchanges or example
questions, add 2-3 examples of good tutoring questions like:
- "What do you think the first step should be?"
- "Can you identify what type of problem this is?"
- "What happens if you try substituting the value you found?"

CRITICAL:
- The prompt MUST contain "{{{{ problem }}}}" as a placeholder
- Preserve the core meaning and strategy
- Make minimal changes — only apply the 3 passes above

Return ONLY the reframed system prompt, nothing else."""


class TutoringFRAMEAdapter:
    """FRAME adapter for math tutoring prompt optimization.

    Extends TextGrad with a post-gradient reframing pass that enforces
    optimal linguistic patterns discovered in analysis.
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
        max_iterations: int = 50,
        eval_batch_size: int = 10,
        run_dir: str = "runs/frame",
        checkpoint: dict | None = None,
        patience: int = 15,
    ) -> dict[str, Any]:
        """Run FRAME optimization loop."""
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        logger = OptimizationLogger(run_dir, "frame")

        current_prompt = seed_prompt
        best_prompt = seed_prompt
        best_score = float("-inf")
        start_iter = 0

        if checkpoint is not None:
            current_prompt = checkpoint["current_prompt"]
            best_prompt = checkpoint["best_prompt"]
            best_score = checkpoint["best_score"]
            start_iter = checkpoint["iteration"] + 1

        # Apply initial reframing to seed prompt
        if start_iter == 0:
            reframed = self._reframe(current_prompt)
            if reframed and "{{ problem }}" in reframed:
                current_prompt = reframed
                tqdm.write("Applied initial reframing to seed prompt")

        es_tracker = EarlyStopTracker(patience=patience)
        pbar = tqdm(
            range(start_iter, max_iterations),
            desc="FRAME",
            initial=start_iter,
            total=max_iterations,
        )

        for iteration in pbar:
            # Evaluate current prompt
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

            # Compute textual gradient
            gradient = self._compute_gradient(current_prompt, details, score)

            # Apply gradient
            updated = self._apply_gradient(current_prompt, gradient)
            if not updated or "{{ problem }}" not in updated:
                tqdm.write("  Warning: Invalid gradient update, keeping current")
                updated = current_prompt

            # Apply 3-pass reframing (condition-aware frequency)
            # TR: reframe every 3 iterations (thinking reward already guides behavior)
            # Response Reward: reframe every iteration (needs explicit framing correction)
            should_reframe = (
                not self.reward_thinking  # Response Reward: every iteration
                or (iteration + 1) % 3 == 0  # Thinking Reward: every 3 iterations
            )
            if should_reframe:
                reframed = self._reframe(updated)
            else:
                reframed = None

            if reframed and "{{ problem }}" in reframed:
                current_prompt = reframed
            else:
                current_prompt = updated
                tqdm.write("  Warning: Reframing failed, using gradient-only update")

            save_checkpoint(run_dir, "frame", {
                "iteration": iteration,
                "current_prompt": current_prompt,
                "best_prompt": best_prompt,
                "best_score": best_score,
            })

            if es_tracker.step(best_score):
                tqdm.write(f"  Early stopping: no improvement for {patience} iterations")
                break

        # Final evaluation
        final_score, _ = self._evaluate_with_details(
            current_prompt, trainset, eval_batch_size,
        )
        if final_score > best_score:
            best_score = final_score
            best_prompt = current_prompt

        # Save best prompt
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prompt_filename = f"best_tutor_prompt_{timestamp}.txt"
        with open(run_path / prompt_filename, "w") as f:
            f.write(best_prompt)

        result_data = {
            "method": "frame",
            "iterations": max_iterations,
            "best_score": best_score,
            "evolved_prompt_length": len(best_prompt),
        }
        with open(run_path / "frame_result.json", "w") as f:
            json.dump(result_data, f, indent=2)

        return {"best_prompt": best_prompt, "best_score": best_score, "result": result_data}

    def _reframe(self, prompt: str) -> str:
        """Apply 3-pass reframing to a prompt via single LLM call."""
        try:
            response = litellm.completion(
                model=self.optimizer_model,
                messages=[{
                    "role": "user",
                    "content": REFRAME_PROMPT.format(prompt=prompt[:1200]),
                }],
                temperature=0.5,
                max_tokens=1024,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            tqdm.write(f"  Reframe error: {e}")
            return ""

    def _evaluate_with_details(
        self,
        prompt: str,
        trainset: list[dict[str, Any]],
        batch_size: int,
        logger: OptimizationLogger | None = None,
        iteration: int = -1,
    ) -> tuple[float, list[dict[str, Any]]]:
        """Evaluate a prompt and return detailed per-example results."""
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

        response = litellm.completion(
            model=self.optimizer_model,
            messages=[{
                "role": "user",
                "content": GRADIENT_PROMPT.format(
                    prompt=prompt[:800],
                    eval_summary="\n".join(summary_lines),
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
