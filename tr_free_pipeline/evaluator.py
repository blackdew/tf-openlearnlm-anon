"""
Evaluator wrapper for GEPA pipeline.

Wraps the MathRewardCalculator to provide multi-objective scores
for the GEPA adapter. Uses judge prompts from configs/prompts/.
"""

from typing import Any

from reward.math_reward_calculator import MathRewardCalculator


class TutoringEvaluator:
    """Evaluate tutoring dialogs using the math reward system.

    Wraps MathRewardCalculator.calculate() and returns individual
    reward components as multi-objective scores for GEPA tracking.
    """

    def __init__(
        self,
        prompts_dir: str = "configs/prompts",
        lambda_penalty: float = 0.75,
        k_samples: int = 8,
        judge_model: str = "gpt-4o-mini",
        student_model: str = "meta-llama/llama-3.1-8b-instruct",
        api_provider: str = "openrouter",
        student_provider: str | None = None,
        student_base_url: str | None = None,
    ):
        self.reward_calculator = MathRewardCalculator(
            prompts_dir=prompts_dir,
            lambda_penalty=lambda_penalty,
            k_samples=k_samples,
            judge_model=judge_model,
            student_model=student_model,
            api_provider=api_provider,
            student_provider=student_provider,
            student_base_url=student_base_url,
        )

    def evaluate(
        self,
        dialog: list[dict[str, str]],
        solution: str,
        student_prompt: str,
        thinking_content: str | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Calculate all reward components for a tutoring dialog.

        Args:
            dialog: Multi-turn dialog messages.
            solution: Correct answer string.
            student_prompt: System prompt used for the student model.
            thinking_content: Extracted <think> content, if any.

        Returns:
            Dict with:
            - r_sol, r_leak, r_help, r_think, r_total: float scores
            - objective_scores: dict mapping objective names to scores
            - details: dict with helpfulness_criteria, thinking_criteria
        """
        result = self.reward_calculator.calculate(
            dialog=dialog,
            solution=solution,
            student_prompt=student_prompt,
            tutor_thinking=thinking_content,
        )

        return result
