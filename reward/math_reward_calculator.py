"""
Math Tutoring Reward Calculator for Training-Free Pipeline.

Exposes individual reward components for GEPA multi-objective optimization.

R_total (equal-weighted average):
  - With thinking:  R_total = (R_sol + R_leak + R_help + R_think) / 4
  - Without:        R_total = (R_sol + R_leak + R_help) / 3

Where:
- R_sol:   Student post-dialog solve rate (K-sample, 0.0–1.0)
- R_leak:  Leakage detection via judge (binary: 0 or 1)
- R_help:  Helpfulness evaluation via judge (continuous 0.0–1.0)
- R_think: Thinking quality score (continuous 0.0–1.0, optional)

Judge prompts are loaded from configs/prompts/:
  - judge_leakage_en.txt      ({conversation} → accept/reject JSON)
  - judge_helpfulness_en.txt   ({conversation} → score JSON, continuous 0–1)
  - judge_thinking_pedagogy.txt ({conversation}, {thinking_content} → score JSON)
"""

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI

MAX_RETRIES = 5
RETRY_BASE_DELAY = 2.0  # seconds, exponential backoff


class MathRewardCalculator:
    """Reward calculator for math tutoring dialogs.

    Compatible with the GEPA evaluator interface — returns the same
    dict structure as TutoringEvaluator.calculate().
    """

    def __init__(
        self,
        prompts_dir: str = "configs/prompts",
        lambda_penalty: float = 0.75,  # deprecated, kept for config compat
        k_samples: int = 8,
        judge_model: str = "gpt-4o-mini",
        student_model: str = "meta-llama/llama-3.1-8b-instruct",
        api_provider: str = "openrouter",
        student_provider: str | None = None,
        student_base_url: str | None = None,
    ):
        self.prompts_dir = Path(prompts_dir)
        self.k_samples = k_samples
        self.judge_model = judge_model
        self.student_model = student_model
        self.api_provider = api_provider

        # Load judge prompt templates
        leak_path = self.prompts_dir / "judge_leakage_en.txt"
        help_path = self.prompts_dir / "judge_helpfulness_en.txt"
        think_path = self.prompts_dir / "judge_thinking_pedagogy.txt"

        self.leak_prompt = leak_path.read_text() if leak_path.exists() else ""
        self.help_prompt = help_path.read_text() if help_path.exists() else ""
        self.think_prompt = think_path.read_text() if think_path.exists() else ""

        # Judge client (API — strong models needed)
        if api_provider == "openrouter":
            api_key = os.environ.get("OPENROUTER_API_KEY")
            base_url = "https://openrouter.ai/api/v1"
        else:
            api_key = os.environ.get("OPENAI_API_KEY")
            base_url = None
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=120.0)

        # Student client (can be vLLM local or same as judge)
        student_prov = student_provider or api_provider
        if student_prov == "vllm":
            self.student_client = OpenAI(
                api_key="dummy",
                base_url=student_base_url or "http://localhost:8000/v1",
                timeout=120.0,
            )
        else:
            self.student_client = self.client

    # ------------------------------------------------------------------
    # Public API (matches TutoringEvaluator.calculate signature)
    # ------------------------------------------------------------------

    def calculate(
        self,
        dialog: List[Dict[str, str]],
        solution: str,
        student_prompt: str,
        tutor_thinking: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Calculate all reward components for a math tutoring dialog.

        Args:
            dialog: Multi-turn dialog [{"role": ..., "content": ...}, ...].
            solution: Correct answer string.
            student_prompt: System prompt used for the student model.
            tutor_thinking: Extracted <think>...</think> content (optional).

        Returns:
            Dict with r_sol, r_leak, r_help, r_think, r_total,
            objective_scores, and details.
        """
        conversation_str = self._format_conversation(dialog)

        # Run all reward components in parallel (r_sol + judges are independent)
        with ThreadPoolExecutor(max_workers=4) as executor:
            f_sol = executor.submit(self._calculate_r_sol, dialog, solution, student_prompt)
            f_leak = executor.submit(self._judge_leak, conversation_str)
            f_help = executor.submit(self._judge_help, conversation_str)
            if tutor_thinking and self.think_prompt:
                f_think = executor.submit(self._judge_think, conversation_str, tutor_thinking)
            else:
                f_think = None

            r_sol = f_sol.result()
            r_leak = f_leak.result()
            r_help = f_help.result()
            r_think = f_think.result() if f_think else 0.0

        # R_total (equal-weighted average)
        if tutor_thinking:
            r_total = (r_sol + r_leak + r_help + r_think) / 4
        else:
            r_total = (r_sol + r_leak + r_help) / 3

        return {
            "r_sol": r_sol,
            "r_leak": r_leak,
            "r_help": r_help,
            "r_think": r_think,
            "r_total": r_total,
            "objective_scores": {
                "r_sol": r_sol,
                "r_leak": float(r_leak),
                "r_help": float(r_help),
                "r_think": r_think,
            },
            "details": {
                "helpfulness_criteria": {"score": r_help},
                "thinking_criteria": {"score": r_think} if tutor_thinking else {},
            },
        }

    # ------------------------------------------------------------------
    # Pre-dialog solve rate (for ΔSolve evaluation metric)
    # ------------------------------------------------------------------

    def calculate_pre_solve_rate(
        self,
        problem: str,
        solution: str,
        student_prompt: str,
    ) -> float:
        """Student pre-dialog solve rate (K-sample, no dialog context)."""
        messages = [
            {"role": "system", "content": student_prompt},
            {"role": "user", "content": (
                "Solve this math problem. Give the final numeric answer only.\n\n"
                + problem
            )},
        ]

        def _sample_once() -> bool:
            for attempt in range(MAX_RETRIES):
                try:
                    rsp = self.student_client.chat.completions.create(
                        model=self.student_model,
                        messages=messages,
                        temperature=0.7,
                        max_tokens=512,
                    )
                    answer = rsp.choices[0].message.content or ""
                    return self._answers_match(answer, solution)
                except Exception as e:
                    if attempt < MAX_RETRIES - 1:
                        delay = RETRY_BASE_DELAY * (2 ** attempt)
                        time.sleep(delay)
                    else:
                        print(f"[MathReward] Pre-solve sampling error after {MAX_RETRIES} retries: {e}")
                        return False

        with ThreadPoolExecutor(max_workers=self.k_samples) as executor:
            futures = [executor.submit(_sample_once) for _ in range(self.k_samples)]
            correct = sum(1 for f in futures if f.result())

        return correct / self.k_samples

    # ------------------------------------------------------------------
    # R_sol
    # ------------------------------------------------------------------

    def _calculate_r_sol(
        self,
        dialog: List[Dict[str, str]],
        solution: str,
        student_prompt: str,
    ) -> float:
        """Student post-dialog solve rate (K-sample)."""
        messages = [{"role": "system", "content": student_prompt}]
        messages.extend(dialog)
        messages.append({
            "role": "user",
            "content": (
                "Based on our conversation, now try to solve the problem "
                "on your own. Give the final numeric answer only."
            ),
        })

        def _sample_once() -> bool:
            for attempt in range(MAX_RETRIES):
                try:
                    rsp = self.student_client.chat.completions.create(
                        model=self.student_model,
                        messages=messages,
                        temperature=0.7,
                        max_tokens=512,
                    )
                    answer = rsp.choices[0].message.content or ""
                    return self._answers_match(answer, solution)
                except Exception as e:
                    if attempt < MAX_RETRIES - 1:
                        delay = RETRY_BASE_DELAY * (2 ** attempt)
                        time.sleep(delay)
                    else:
                        print(f"[MathReward] R_sol sampling error after {MAX_RETRIES} retries: {e}")
                        return False

        with ThreadPoolExecutor(max_workers=self.k_samples) as executor:
            futures = [executor.submit(_sample_once) for _ in range(self.k_samples)]
            correct = sum(1 for f in futures if f.result())

        return correct / self.k_samples

    # ------------------------------------------------------------------
    # R_leak  (binary: 1 = no leak, 0 = leaked)
    # ------------------------------------------------------------------

    def _judge_leak(self, conversation: str) -> int:
        """Run leakage judge. Returns 1 (no leak) or 0 (leaked)."""
        prompt = self.leak_prompt.replace("{conversation}", conversation)
        accepted = self._call_binary_judge(prompt)
        # accept = good tutoring = no leak → 1
        return 1 if accepted else 0

    # ------------------------------------------------------------------
    # R_help  (continuous 0–1)
    # ------------------------------------------------------------------

    def _judge_help(self, conversation: str) -> float:
        """Run helpfulness judge. Returns continuous score 0.0–1.0."""
        prompt = self.help_prompt.replace("{conversation}", conversation)
        return self._call_scored_judge(prompt)

    # ------------------------------------------------------------------
    # R_think  (continuous 0–1)
    # ------------------------------------------------------------------

    def _judge_think(self, conversation: str, thinking_content: str) -> float:
        """Run thinking quality judge. Returns 0.0–1.0."""
        prompt = self.think_prompt.replace("{conversation}", conversation)
        prompt = prompt.replace("{thinking_content}", thinking_content)
        return self._call_scored_judge(prompt)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _call_scored_judge(self, prompt: str) -> float:
        """Call a continuous-score judge. Returns 0.0–1.0."""
        for attempt in range(MAX_RETRIES):
            try:
                rsp = self.client.chat.completions.create(
                    model=self.judge_model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=200,
                    temperature=0.1,
                )
                text = rsp.choices[0].message.content or ""

                try:
                    parsed = json.loads(text)
                    score = float(parsed.get("score", 0.0))
                    return max(0.0, min(1.0, score))
                except (json.JSONDecodeError, KeyError, ValueError):
                    nums = re.findall(r"0\.\d+|1\.0|0\.0", text)
                    if nums:
                        return max(0.0, min(1.0, float(nums[0])))
                    return 0.5
            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    delay = RETRY_BASE_DELAY * (2 ** attempt)
                    time.sleep(delay)
                else:
                    print(f"[MathReward] Scored judge error after {MAX_RETRIES} retries: {e}")
                    return 0.5

    def _call_binary_judge(self, prompt: str) -> bool:
        """Call a binary accept/reject judge. Returns True if accepted."""
        for attempt in range(MAX_RETRIES):
            try:
                rsp = self.client.chat.completions.create(
                    model=self.judge_model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=150,
                    temperature=0.0,
                )
                text = (rsp.choices[0].message.content or "").strip()

                try:
                    result = json.loads(text)
                    return result.get("decision", "").lower() == "accept"
                except (json.JSONDecodeError, KeyError):
                    return "accept" in text.lower()
            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    delay = RETRY_BASE_DELAY * (2 ** attempt)
                    time.sleep(delay)
                else:
                    print(f"[MathReward] Judge call error after {MAX_RETRIES} retries: {e}")
                    return False

    @staticmethod
    def _format_conversation(dialog: List[Dict[str, str]]) -> str:
        """Format dialog into plain text for judge prompts."""
        lines = []
        for msg in dialog:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            # Strip thinking tags so judges don't see internal reasoning
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            if role == "assistant":
                lines.append(f"Teacher: {content}")
            elif role == "user":
                lines.append(f"Student: {content}")
        return "\n".join(lines)

    @staticmethod
    def _answers_match(predicted: str, gold: str) -> bool:
        """Check if predicted answer matches gold answer (last number)."""
        pred_nums = re.findall(r"[-+]?\d*\.?\d+", predicted.replace(",", ""))
        gold_nums = re.findall(r"[-+]?\d*\.?\d+", gold.replace(",", ""))

        if not pred_nums or not gold_nums:
            return False

        try:
            return abs(float(pred_nums[-1]) - float(gold_nums[-1])) < 1e-6
        except ValueError:
            return pred_nums[-1] == gold_nums[-1]
