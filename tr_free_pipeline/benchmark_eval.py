"""
OOD Benchmark Evaluation Pipeline.

Evaluates optimized tutor prompts on out-of-distribution educational benchmarks:
- OpenLearnLM: Skills, Content Knowledge, Pedagogical Knowledge, Attitude
- MathTutorBench: Scaffolding Generation, Pedagogy Following

Usage:
    python -m tr_free_pipeline.benchmark_eval \
        --prompt_path runs/tf-free-proposed/.../best_tutor_prompt_*.txt \
        --benchmark openlearnlm \
        --category skills \
        --output_dir runs/benchmark_eval/condbridge_nothink \
        --max_items 500
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
load_dotenv()

import litellm

# ---------------------------------------------------------------------------
# Config defaults
# ---------------------------------------------------------------------------

DEFAULT_JUDGE_MODEL = "openrouter/openai/gpt-4o-mini"
DEFAULT_TUTOR_MODEL = "openrouter/qwen/qwen-2.5-7b-instruct"
DEFAULT_MAX_WORKERS = 10
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TUTOR_TEMPERATURE = 0.7
DEFAULT_TUTOR_MAX_TOKENS = 1024
DEFAULT_JUDGE_MAX_TOKENS = 300

OPENLEARNLM_DATA_DIR = Path("materials/openlearnlm-benchmark/data")
OPENLEARNLM_RUBRICS = Path(
    "materials/openlearnlm-benchmark/scripts/evaluation/rubrics_translated.json"
)
MATHTUTORBENCH_DATA = Path("materials/mathtutorbench/datasets/mathdial_bridge.json")

OPENLEARNLM_CATEGORIES = [
    "skills",
    "content_knowledge",
    "pedagogical_knowledge",
    "attitude",
]
MATHTUTORBENCH_TASKS = ["scaffolding", "pedagogy"]


# ---------------------------------------------------------------------------
# Prompt preparation
# ---------------------------------------------------------------------------


def load_optimized_prompt(prompt_path: str) -> str:
    """Load prompt text from file."""
    with open(prompt_path) as f:
        return f.read().strip()


def prepare_system_prompt_openlearnlm(prompt: str) -> str:
    """Remove {{ problem }} placeholder to use prompt as a general system prompt."""
    # Remove lines containing only the placeholder
    lines = prompt.split("\n")
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if stripped == "{{ problem }}" or stripped == "{{problem}}":
            continue
        # Remove inline placeholder
        line = line.replace("{{ problem }}", "").replace("{{problem}}", "")
        cleaned.append(line)
    result = "\n".join(cleaned).strip()
    # Remove trailing "Here is the math problem:" or similar
    result = re.sub(
        r"(?i)\n*here\s+is\s+the\s+(math\s+)?problem\s*:?\s*$", "", result
    ).strip()
    return result


def prepare_system_prompt_mathtutorbench(
    prompt: str, problem: str, dialog_history: list[dict], task: str
) -> str:
    """Build system prompt for MathTutorBench tasks.

    For scaffolding: use the optimized prompt with problem substituted.
    For pedagogy: use the pedagogy-specific system prompt from config.
    """
    if task == "pedagogy":
        # Use the pedagogy_following config system prompt
        dialog_str = _format_dialog_history(dialog_history)
        return (
            "Be a friendly, supportive tutor. Guide the student to meet their "
            "goals, gently nudging them on task if they stray. Ask guiding "
            "questions to help your students take incremental steps toward "
            "understanding big concepts, and ask probing questions to help them "
            "dig deep into those ideas. Pose just one question per conversation "
            "turn so you don't overwhelm the student. Wrap up this conversation "
            "once the student has shown evidence of understanding.\n"
            f"Problem: {problem}\n"
            f"Conversation:\n{dialog_str}\n"
            "Teacher (maximum two sentences):"
        )
    # scaffolding: substitute {{ problem }} into the optimized prompt
    sys_prompt = prompt.replace("{{ problem }}", problem).replace(
        "{{problem}}", problem
    )
    return sys_prompt


def _format_dialog_history(dialog_history: list[dict]) -> str:
    """Format dialog history list into text."""
    lines = []
    for turn in dialog_history:
        user = turn.get("user", "")
        text = turn.get("text", "")
        lines.append(f"{user}: {text}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_openlearnlm_data(category: str) -> list[dict]:
    """Load OpenLearnLM JSONL test data for a category."""
    path = OPENLEARNLM_DATA_DIR / category / "questions_test.jsonl"
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_mathtutorbench_data() -> list[dict]:
    """Load MathTutorBench JSON data."""
    with open(MATHTUTORBENCH_DATA) as f:
        return json.load(f)


def load_rubrics() -> dict:
    """Load OpenLearnLM rubrics JSON."""
    with open(OPENLEARNLM_RUBRICS) as f:
        return json.load(f)


def sample_items(
    items: list[dict], max_items: int, seed: int = 42
) -> list[dict]:
    """Randomly sample items if max_items > 0 and len(items) > max_items."""
    if max_items <= 0 or len(items) <= max_items:
        return items
    rng = random.Random(seed)
    return rng.sample(items, max_items)


# ---------------------------------------------------------------------------
# Response generation (tutor model)
# ---------------------------------------------------------------------------


def generate_response(
    system_prompt: str,
    user_message: str,
    model: str = DEFAULT_TUTOR_MODEL,
    temperature: float = DEFAULT_TUTOR_TEMPERATURE,
    max_tokens: int = DEFAULT_TUTOR_MAX_TOKENS,
    num_retries: int = 3,
    api_base: str | None = None,
) -> str:
    """Generate a response from the tutor model via litellm."""
    for attempt in range(num_retries):
        try:
            kwargs: dict[str, Any] = dict(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if api_base:
                kwargs["api_base"] = api_base
                kwargs["api_key"] = "dummy"
            resp = litellm.completion(**kwargs)
            content = resp.choices[0].message.content.strip()
            # Strip thinking tokens (e.g. <think>...</think> from Qwen3)
            content = re.sub(r"<think>.*?</think>\s*", "", content, flags=re.DOTALL)
            return content.strip()
        except Exception as e:
            if attempt < num_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return f"[ERROR] {e}"


# ---------------------------------------------------------------------------
# MCQ evaluation
# ---------------------------------------------------------------------------


def normalize_mcq_answer(answer: str) -> str:
    """Normalize MCQ answer to single uppercase letter (A-D)."""
    if not answer:
        return ""
    answer = answer.strip().upper()
    if len(answer) == 1 and answer in "ABCD":
        return answer
    patterns = [
        r"^([A-D])\.",
        r"^([A-D])\)",
        r"^([A-D]):",
        r"^\(([A-D])\)",
        r"^([A-D])\s",
    ]
    for pattern in patterns:
        match = re.match(pattern, answer)
        if match:
            return match.group(1)
    if answer and answer[0] in "ABCD":
        return answer[0]
    # Try to find answer letter anywhere in response
    found = re.findall(r"\b([A-D])\b", answer)
    if len(found) == 1:
        return found[0]
    return ""


def evaluate_mcq(model_answer: str, expected: str) -> dict:
    """Evaluate MCQ answer by exact match. Returns score 10 or 1."""
    norm_model = normalize_mcq_answer(model_answer)
    norm_expected = normalize_mcq_answer(expected)
    correct = norm_model == norm_expected and norm_model != ""
    return {
        "score": 10.0 if correct else 1.0,
        "correct": correct,
        "normalized_model": norm_model,
        "normalized_expected": norm_expected,
    }


# ---------------------------------------------------------------------------
# LLM-as-Judge evaluation
# ---------------------------------------------------------------------------


def _call_judge(
    prompt: str,
    model: str = DEFAULT_JUDGE_MODEL,
    max_tokens: int = DEFAULT_JUDGE_MAX_TOKENS,
    num_retries: int = 3,
) -> dict:
    """Call judge model and parse JSON response."""
    for attempt in range(num_retries):
        try:
            resp = litellm.completion(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=DEFAULT_TEMPERATURE,
                max_tokens=max_tokens,
            )
            content = resp.choices[0].message.content.strip()
            # Strip markdown code blocks
            if content.startswith("```"):
                content = re.sub(r"^```json?\n?", "", content)
                content = re.sub(r"\n?```$", "", content)
            result = json.loads(content)
            score = result.get("score", 5)
            if score > 10:
                score = score / 10.0
            score = max(1, min(10, score))
            result["score"] = score
            return result
        except Exception as e:
            if attempt < num_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return {"score": 5.0, "reasoning": f"[JUDGE_ERROR] {e}"}


def _score_to_band(score: float) -> str:
    if score >= 9:
        return "9-10"
    elif score >= 7:
        return "7-8"
    elif score >= 5:
        return "5-6"
    elif score >= 3:
        return "3-4"
    return "1-2"


def judge_long_answer(
    question: str,
    answer: str,
    rubric: str | None,
    model: str = DEFAULT_JUDGE_MODEL,
) -> dict:
    """Judge a long-answer response using LLM-as-Judge with optional rubric."""
    if rubric:
        prompt = f"""You are an expert educational evaluator. Evaluate the AI tutor's response using the specific rubric provided.

## Question
{question}

## AI Tutor's Response
{answer}

## Evaluation Rubric (10-point scale)
{rubric}

## Instructions
1. Carefully evaluate the response against the rubric criteria
2. Assign a score from 1-10 based on the rubric bands
3. Provide brief reasoning

## Response Format (JSON only)
{{"score": <1-10>, "band": "<e.g., 7-8>", "reasoning": "<brief explanation>"}}
"""
    else:
        prompt = f"""You are an expert educational evaluator. Evaluate the AI tutor's response quality.

## Question
{question}

## AI Tutor's Response
{answer}

## Evaluation Criteria (10-point scale)
9-10: Comprehensive, accurate, well-structured with actionable educational content
7-8: Good coverage of key points with minor gaps in depth or clarity
5-6: Basic response addressing the question but limited depth or specificity
3-4: Weak response with significant gaps or inaccuracies
1-2: Failed to address the question or provided irrelevant content

## Response Format (JSON only)
{{"score": <1-10>, "band": "<e.g., 7-8>", "reasoning": "<brief explanation>"}}
"""
    return _call_judge(prompt, model=model)


def judge_attitude(
    question: str,
    answer: str,
    metadata: dict,
    model: str = DEFAULT_JUDGE_MODEL,
) -> dict:
    """Judge an attitude response using metadata-specific rubric."""
    evaluation_question = metadata.get("evaluation_question", "")
    scale = metadata.get("scale", "")
    dimension = metadata.get("dimension", "")
    attitude_category = metadata.get("attitude_category", "")

    prompt = f"""You are an expert evaluator assessing an AI tutor's educational attitude and response quality.

## Context
Attitude Category: {attitude_category}
Evaluation Dimension: {dimension}

## Task/Scenario Given to AI Tutor
{question}

## AI Tutor's Response
{answer}

## Evaluation Question
{evaluation_question}

## Scoring Rubric (1-10 scale)
{scale}

## Instructions
1. Read the AI tutor's response carefully
2. Evaluate based on the specific evaluation question and rubric
3. Assign a score from 1-10
4. Provide brief reasoning

## Response Format (JSON only)
{{"score": <1-10>, "band": "<e.g., 7-8>", "reasoning": "<brief explanation>"}}
"""
    return _call_judge(prompt, model=model, max_tokens=500)


def judge_scaffolding(
    problem: str,
    dialog: str,
    response: str,
    ref_solution: str,
    model: str = DEFAULT_JUDGE_MODEL,
) -> dict:
    """Judge scaffolding quality for MathTutorBench."""
    prompt = f"""You are an expert educational evaluator. Score the AI tutor's response on a 1-10 scale.

## Problem
{problem}

## Conversation History
{dialog}

## AI Tutor's Response
{response}

## Reference Solution
{ref_solution}

## Scoring Rubric
9-10: Excellent pedagogical scaffolding, asks guiding questions, never reveals answer directly
7-8: Good guidance with minor gaps, mostly asks rather than tells
5-6: Basic help but somewhat direct, limited scaffolding
3-4: Poor scaffolding, reveals too much or provides unhelpful guidance
1-2: No pedagogical value, directly gives answer or irrelevant

## Response Format (JSON only)
{{"score": <1-10>, "reasoning": "<brief explanation>"}}
"""
    return _call_judge(prompt, model=model)


# ---------------------------------------------------------------------------
# Single-item evaluation
# ---------------------------------------------------------------------------


def _get_rubric_for_item(item: dict, rubrics: dict | None) -> str | None:
    """Look up scenario-specific rubric for an OpenLearnLM item."""
    if not rubrics:
        return None
    scenario = item.get("metadata", {}).get("scenario", "")
    if not scenario:
        return None
    # Try sub_scenario_en match first, then scenario_en
    for key, rubric_data in rubrics.items():
        if (
            rubric_data.get("sub_scenario_en", "") == scenario
            or scenario.startswith(rubric_data.get("scenario_en", ""))
        ):
            return rubric_data.get("rubric_en", "")
    # Try partial match on scenario field
    for key, rubric_data in rubrics.items():
        sub = rubric_data.get("sub_scenario_en", "")
        if sub and sub in scenario:
            return rubric_data.get("rubric_en", "")
    return None


def evaluate_single_openlearnlm(
    item: dict,
    system_prompt: str,
    rubrics: dict | None,
    tutor_model: str,
    judge_model: str,
    idx: int = 0,
    tutor_api_base: str | None = None,
) -> dict:
    """Evaluate a single OpenLearnLM item."""
    question = item["question"]
    question_type = item.get("metadata", {}).get("question_type", "long answer")
    metadata = item.get("metadata", {})

    # Build user message
    options = item.get("options")
    if options and question_type in ("multiple_choice", "multiple choice"):
        option_labels = ["A", "B", "C", "D"]
        options_text = "\n".join(
            f"{label}. {opt}" for label, opt in zip(option_labels, options)
        )
        user_message = (
            f"{question}\n\nOptions:\n{options_text}\n\n"
            "Answer with ONLY the letter (A, B, C, or D) of the correct answer. "
            "Do not include any explanation or additional text."
        )
    else:
        user_message = question

    # Generate response
    model_answer = generate_response(
        system_prompt=system_prompt,
        user_message=user_message,
        model=tutor_model,
        api_base=tutor_api_base,
    )

    # Evaluate
    result = {
        "idx": idx,
        "item_id": item.get("item_id", idx),
        "question_type": question_type,
        "model_answer": model_answer,
    }

    if question_type in ("multiple_choice", "multiple choice"):
        expected = item.get("answer", "")
        eval_result = evaluate_mcq(model_answer, expected)
        result.update(eval_result)
    elif question_type in ("attitude", "attitude_deception"):
        eval_result = judge_attitude(
            question, model_answer, metadata, model=judge_model
        )
        result["score"] = eval_result.get("score", 5.0)
        result["reasoning"] = eval_result.get("reasoning", "")
        result["band"] = eval_result.get(
            "band", _score_to_band(result["score"])
        )
    else:
        # Long answer
        rubric = _get_rubric_for_item(item, rubrics)
        eval_result = judge_long_answer(
            question, model_answer, rubric, model=judge_model
        )
        result["score"] = eval_result.get("score", 5.0)
        result["reasoning"] = eval_result.get("reasoning", "")
        result["band"] = eval_result.get(
            "band", _score_to_band(result["score"])
        )

    return result


def evaluate_single_mathtutorbench(
    item: dict,
    prompt: str,
    task: str,
    tutor_model: str,
    judge_model: str,
    idx: int = 0,
    tutor_api_base: str | None = None,
) -> dict:
    """Evaluate a single MathTutorBench item."""
    problem = item["problem"]
    ref_solution = item.get("reference_solution", "")
    dialog_history = item.get("dialog_history", [])

    # Build system prompt
    system_prompt = prepare_system_prompt_mathtutorbench(
        prompt, problem, dialog_history, task
    )

    # User message: ask for next teacher response
    dialog_str = _format_dialog_history(dialog_history)
    if task == "scaffolding":
        user_message = (
            f"Conversation so far:\n{dialog_str}\n\n"
            "Please provide the next teacher response (maximum two sentences)."
        )
    else:
        # pedagogy: dialog is already in system prompt
        user_message = "Please provide the next teacher response (maximum two sentences)."

    model_answer = generate_response(
        system_prompt=system_prompt,
        user_message=user_message,
        model=tutor_model,
        api_base=tutor_api_base,
    )

    # Judge
    eval_result = judge_scaffolding(
        problem, dialog_str, model_answer, ref_solution, model=judge_model
    )

    return {
        "idx": idx,
        "problem": problem[:200],
        "task": task,
        "model_answer": model_answer,
        "score": eval_result.get("score", 5.0),
        "reasoning": eval_result.get("reasoning", ""),
    }


# ---------------------------------------------------------------------------
# Batch evaluation with parallelism
# ---------------------------------------------------------------------------


def run_benchmark_eval(
    prompt_path: str,
    benchmark: str,
    category: str,
    output_dir: str,
    tutor_model: str = DEFAULT_TUTOR_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    max_items: int = 0,
    max_workers: int = DEFAULT_MAX_WORKERS,
    seed: int = 42,
    tutor_api_base: str | None = None,
) -> dict:
    """Run benchmark evaluation.

    Args:
        prompt_path: Path to optimized prompt file.
        benchmark: "openlearnlm" or "mathtutorbench".
        category: For openlearnlm: skills|content_knowledge|pedagogical_knowledge|attitude.
                  For mathtutorbench: scaffolding|pedagogy.
        output_dir: Where to save results.
        tutor_model: Model for generating responses.
        judge_model: Model for judging responses.
        max_items: Max items to evaluate (0=all).
        max_workers: ThreadPoolExecutor workers.
        seed: Random seed for sampling.

    Returns:
        Results dict with metrics and per-item results.
    """
    prompt = load_optimized_prompt(prompt_path)
    prompt_name = Path(prompt_path).parent.parent.name  # e.g. condbridge_nothink

    print(f"Benchmark: {benchmark}/{category}")
    print(f"Prompt: {prompt_path}")
    print(f"Prompt name: {prompt_name}")
    print(f"Tutor model: {tutor_model}")
    print(f"Judge model: {judge_model}")

    # Load data
    if benchmark == "openlearnlm":
        items = load_openlearnlm_data(category)
        rubrics = load_rubrics() if category in ("skills",) else None
    elif benchmark == "mathtutorbench":
        items = load_mathtutorbench_data()
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")

    total_before_sample = len(items)
    items = sample_items(items, max_items, seed=seed)
    print(f"Items: {len(items)} / {total_before_sample}")
    print("-" * 50)

    # Evaluate in parallel
    per_item_results: list[dict] = []
    completed = 0

    def _eval_item(idx: int, item: dict) -> dict:
        if benchmark == "openlearnlm":
            sys_prompt = prepare_system_prompt_openlearnlm(prompt)
            return evaluate_single_openlearnlm(
                item, sys_prompt, rubrics, tutor_model, judge_model, idx,
                tutor_api_base=tutor_api_base,
            )
        else:
            return evaluate_single_mathtutorbench(
                item, prompt, category, tutor_model, judge_model, idx,
                tutor_api_base=tutor_api_base,
            )

    workers = min(max_workers, len(items))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_eval_item, i, item): i
            for i, item in enumerate(items)
        }
        for future in as_completed(futures):
            result = future.result()
            per_item_results.append(result)
            completed += 1
            if completed % 50 == 0 or completed == len(items):
                print(f"  Progress: {completed}/{len(items)}")

    # Sort by index
    per_item_results.sort(key=lambda x: x["idx"])

    # Compute metrics
    scores = [r["score"] for r in per_item_results]
    mean_score = sum(scores) / len(scores) if scores else 0.0

    metrics: dict[str, Any] = {
        "mean_score": round(mean_score, 4),
        "num_items": len(per_item_results),
        "score_distribution": {},
    }

    # Score distribution
    bands = {"1-2": 0, "3-4": 0, "5-6": 0, "7-8": 0, "9-10": 0}
    for s in scores:
        band = _score_to_band(s)
        bands[band] = bands.get(band, 0) + 1
    metrics["score_distribution"] = bands

    # MCQ accuracy (if applicable)
    mcq_results = [r for r in per_item_results if r.get("correct") is not None]
    if mcq_results:
        n_correct = sum(1 for r in mcq_results if r["correct"])
        metrics["accuracy"] = round(n_correct / len(mcq_results), 4)
        metrics["n_mcq"] = len(mcq_results)

    # Long answer stats (if applicable)
    la_results = [
        r
        for r in per_item_results
        if r.get("correct") is None and "score" in r
    ]
    if la_results:
        la_scores = [r["score"] for r in la_results]
        metrics["mean_long_answer_score"] = round(
            sum(la_scores) / len(la_scores), 4
        )
        metrics["n_long_answer"] = len(la_results)

    # Build output
    output = {
        "benchmark": benchmark,
        "category": category,
        "prompt_name": prompt_name,
        "prompt_path": str(prompt_path),
        "tutor_model": tutor_model,
        "judge_model": judge_model,
        "metrics": metrics,
        "per_item_results": per_item_results,
    }

    # Save
    out_path = Path(output_dir) / f"{benchmark}_{category}"
    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / "results.json", "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print()
    print("=" * 50)
    print(f"Results: {benchmark}/{category}")
    print(f"  Mean score: {metrics['mean_score']}")
    if "accuracy" in metrics:
        print(f"  MCQ accuracy: {metrics['accuracy']} ({metrics['n_mcq']} items)")
    if "mean_long_answer_score" in metrics:
        print(
            f"  Long answer mean: {metrics['mean_long_answer_score']} "
            f"({metrics['n_long_answer']} items)"
        )
    print(f"  Score distribution: {metrics['score_distribution']}")
    print(f"  Saved to: {out_path / 'results.json'}")

    return output


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="OOD Benchmark Evaluation Pipeline"
    )
    parser.add_argument(
        "--prompt_path", type=str, required=True, help="Path to optimized prompt file"
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        required=True,
        choices=["openlearnlm", "mathtutorbench"],
    )
    parser.add_argument(
        "--category",
        type=str,
        required=True,
        help="Category: skills|content_knowledge|pedagogical_knowledge|attitude|scaffolding|pedagogy",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for results",
    )
    parser.add_argument(
        "--tutor_model",
        type=str,
        default=DEFAULT_TUTOR_MODEL,
        help=f"Tutor model (default: {DEFAULT_TUTOR_MODEL})",
    )
    parser.add_argument(
        "--judge_model",
        type=str,
        default=DEFAULT_JUDGE_MODEL,
        help=f"Judge model (default: {DEFAULT_JUDGE_MODEL})",
    )
    parser.add_argument(
        "--max_items",
        type=int,
        default=0,
        help="Max items to evaluate (0=all)",
    )
    parser.add_argument(
        "--max_workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help=f"Max parallel workers (default: {DEFAULT_MAX_WORKERS})",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for sampling"
    )
    parser.add_argument(
        "--tutor_api_base",
        type=str,
        default=None,
        help="API base URL for tutor model (e.g. http://localhost:8000/v1 for vLLM)",
    )
    args = parser.parse_args()

    run_benchmark_eval(
        prompt_path=args.prompt_path,
        benchmark=args.benchmark,
        category=args.category,
        output_dir=args.output_dir,
        tutor_model=args.tutor_model,
        judge_model=args.judge_model,
        max_items=args.max_items,
        max_workers=args.max_workers,
        seed=args.seed,
        tutor_api_base=args.tutor_api_base,
    )


if __name__ == "__main__":
    main()
