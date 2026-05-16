"""
API-based multi-turn dialog simulator for GEPA pipeline.

Generates tutoring conversations between a tutor model and a simulated student.
Supports OpenRouter, OpenAI, and vLLM local server as providers.
"""

import os
import re
from typing import Any

from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI


class DialogSimulator:
    """Generates multi-turn tutor-student dialogs via API calls."""

    def __init__(
        self,
        tutor_model: str = "qwen/qwen2.5-7b-instruct",
        student_model: str = "meta-llama/llama-3.1-8b-instruct",
        tutor_provider: str = "openrouter",
        student_provider: str = "openrouter",
        tutor_base_url: str | None = None,
        student_base_url: str | None = None,
        max_turns: int = 5,
        tutor_temperature: float = 0.8,
        student_temperature: float = 0.7,
        tutor_max_tokens: int = 256,
        student_max_tokens: int = 512,
        thinking_budget: int | None = None,
    ):
        self.tutor_model = tutor_model
        self.student_model = student_model
        self.max_turns = max_turns
        self.tutor_temperature = tutor_temperature
        self.student_temperature = student_temperature
        self.tutor_max_tokens = tutor_max_tokens
        self.student_max_tokens = student_max_tokens
        self.thinking_budget = thinking_budget

        # Initialize tutor client
        self.tutor_client = self._make_client(tutor_provider, tutor_base_url)
        # Initialize student client
        self.student_client = self._make_client(student_provider, student_base_url)

    @staticmethod
    def _make_client(provider: str, base_url: str | None = None) -> OpenAI:
        if provider == "vllm":
            return OpenAI(
                api_key="dummy",
                base_url=base_url or "http://localhost:8000/v1",
                timeout=120.0,
            )
        elif provider == "openrouter":
            return OpenAI(
                api_key=os.environ.get("OPENROUTER_API_KEY"),
                base_url="https://openrouter.ai/api/v1",
                timeout=120.0,
            )
        else:
            return OpenAI(
                api_key=os.environ.get("OPENAI_API_KEY"),
                timeout=120.0,
            )

    def generate_dialog(
        self,
        problem: str,
        tutor_system_prompt: str,
        student_system_prompt: str | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Generate a multi-turn tutoring dialog.

        Args:
            problem: The math problem text.
            tutor_system_prompt: Full system prompt for the tutor (already formatted
                with {{ problem }} replaced).
            student_system_prompt: System prompt for the student simulator
                (already formatted with {{ problem }} replaced).

        Returns:
            Dict with keys:
            - dialog: list of {"role": ..., "content": ...} messages
            - thinking_content: str or None (last <think>...</think> block)
            - all_thinking: list of str (all thinking blocks across turns)
            - tutor_responses: list of str (visible tutor responses per turn)
            - error: str or None
        """
        if student_system_prompt is None:
            student_system_prompt = (
                f"You will act as a student in a conversation with a teacher. "
                f"The conversation is about this math problem: {problem}\n"
                f"Let the teacher guide you. Keep responses brief (1-3 sentences)."
            )

        dialog: list[dict[str, str]] = []
        all_thinking: list[str] = []
        tutor_responses: list[str] = []
        last_thinking: str | None = None

        # Student's initial message is the problem
        dialog.append({"role": "user", "content": problem})

        for turn in range(self.max_turns):
            # --- Tutor turn ---
            tutor_messages = [{"role": "system", "content": tutor_system_prompt}]
            tutor_messages.extend(dialog)

            try:
                create_kwargs = dict(
                    model=self.tutor_model,
                    messages=tutor_messages,
                    temperature=self.tutor_temperature,
                    max_tokens=self.tutor_max_tokens,
                )
                if self.thinking_budget is not None:
                    create_kwargs["extra_body"] = {
                        "reasoning": {"max_tokens": self.thinking_budget}
                    }
                response = self.tutor_client.chat.completions.create(**create_kwargs)
                tutor_content = response.choices[0].message.content or ""
            except Exception as e:
                return {
                    "dialog": dialog,
                    "thinking_content": last_thinking,
                    "all_thinking": all_thinking,
                    "tutor_responses": tutor_responses,
                    "error": f"Tutor API error at turn {turn}: {e}",
                }

            # Extract thinking content
            think_match = re.search(r"<think>(.*?)</think>", tutor_content, re.DOTALL)
            if think_match:
                last_thinking = think_match.group(1).strip()
                all_thinking.append(last_thinking)
                visible_response = re.sub(
                    r"<think>.*?</think>", "", tutor_content, flags=re.DOTALL
                ).strip()
            else:
                visible_response = tutor_content

            tutor_responses.append(visible_response)
            dialog.append({"role": "assistant", "content": tutor_content})

            # --- Student turn (skip on last turn) ---
            if turn < self.max_turns - 1:
                # Build student messages — filter thinking tags from tutor
                student_dialog = self._filter_thinking_for_student(dialog)
                student_messages = [{"role": "system", "content": student_system_prompt}]
                student_messages.extend(student_dialog)

                try:
                    response = self.student_client.chat.completions.create(
                        model=self.student_model,
                        messages=student_messages,
                        temperature=self.student_temperature,
                        max_tokens=self.student_max_tokens,
                    )
                    student_content = response.choices[0].message.content or ""
                except Exception as e:
                    return {
                        "dialog": dialog,
                        "thinking_content": last_thinking,
                        "all_thinking": all_thinking,
                        "tutor_responses": tutor_responses,
                        "error": f"Student API error at turn {turn}: {e}",
                    }

                dialog.append({"role": "user", "content": student_content})

        return {
            "dialog": dialog,
            "thinking_content": last_thinking,
            "all_thinking": all_thinking,
            "tutor_responses": tutor_responses,
            "error": None,
        }

    @staticmethod
    def _filter_thinking_for_student(
        dialog: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        """Remove <think> tags from assistant messages so student doesn't see them."""
        filtered = []
        for msg in dialog:
            if msg["role"] == "assistant":
                content = re.sub(
                    r"<think>.*?</think>", "", msg["content"], flags=re.DOTALL
                ).strip()
                filtered.append({"role": msg["role"], "content": content})
            else:
                filtered.append(msg)
        return filtered
