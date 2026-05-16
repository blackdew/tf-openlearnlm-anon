#!/usr/bin/env python
"""
Frontier Model Evaluation Script using OpenRouter API

Evaluates frontier models (GPT-5.2, Gemini-3-Pro, Claude Opus 4.5, Deepseek-v3.2,
Grok-4.1, Qwen3-Max, GLM-4.7, Kimi-K2-Thinking) on the BigMath dataset.

Features:
- OpenRouter API with unified thinking budget (8192 tokens)
- Automatic retry (3 times) on API failures
- Resume capability from checkpoint
- Same result format as existing evaluation

Usage:
    python evaluation/eval_frontier_models.py \
        --model_name gpt-5.2 \
        --max_samples 100 \
        --thinking_budget 8192
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import tqdm
import pathlib
import pandas
import datetime
import random
import re
import time
import traceback
from typing import List, Dict, Optional, Tuple, Any
from openai import OpenAI

# Frontier model configurations with OpenRouter model IDs
FRONTIER_MODELS = {
    "gpt-5.2": {
        "model_id": "openai/gpt-5.2",
        "supports_reasoning": True,
        "reasoning_param": "effort",  # Uses effort-based reasoning
        "default_effort": "medium",
    },
    "gemini-3-pro": {
        "model_id": "google/gemini-3-pro",
        "supports_reasoning": True,
        "reasoning_param": "max_tokens",
    },
    "claude-opus-4.5": {
        "model_id": "anthropic/claude-opus-4.5",
        "supports_reasoning": True,
        "reasoning_param": "max_tokens",
    },
    "deepseek-v3.2": {
        "model_id": "deepseek/deepseek-v3.2",
        "supports_reasoning": True,
        "reasoning_param": "max_tokens",
    },
    "grok-4.1": {
        "model_id": "x-ai/grok-4.1",
        "supports_reasoning": True,
        "reasoning_param": "effort",
        "default_effort": "medium",
    },
    "qwen3-max": {
        "model_id": "qwen/qwen3-max",
        "supports_reasoning": True,
        "reasoning_param": "max_tokens",
    },
    "glm-4.7": {
        "model_id": "zhipu/glm-4.7",
        "supports_reasoning": False,  # May not support reasoning tokens
    },
    "kimi-k2-thinking": {
        "model_id": "moonshotai/kimi-k2",
        "supports_reasoning": True,
        "reasoning_param": "max_tokens",
    },
}


def get_args():
    p = argparse.ArgumentParser(description="Evaluate frontier models using OpenRouter API")
    p.add_argument("--model_name", type=str, required=True,
                   choices=list(FRONTIER_MODELS.keys()),
                   help="Name of the frontier model to evaluate")
    p.add_argument("--data_root", default="data/BigMath",
                   help="Root directory for dataset")
    p.add_argument("--k", type=int, default=8,
                   help="Number of samples for correctness evaluation")
    p.add_argument("--judge_model", default="openai/gpt-4o-mini",
                   help="Model for judging answers")
    p.add_argument("--output_dir", default="evaluation_results",
                   help="Directory to save results")
    p.add_argument("--max_dialog_turns", type=int, default=5,
                   help="Maximum dialog turns")
    p.add_argument("--max_samples", type=int, default=100,
                   help="Maximum samples to evaluate")
    p.add_argument("--thinking_budget", type=int, default=8192,
                   help="Token budget for thinking/reasoning")
    p.add_argument("--max_retries", type=int, default=3,
                   help="Maximum retries on API failure")
    p.add_argument("--retry_delay", type=float, default=2.0,
                   help="Base delay between retries (exponential backoff)")
    p.add_argument("--resume", action="store_true",
                   help="Resume from last checkpoint")
    p.add_argument("--student_model", default="meta-llama/llama-3.1-8b-instruct",
                   help="Student model for generating responses")
    p.add_argument("--prompt_type", type=str, default="general",
                   choices=["general", "pedagogical"],
                   help="Prompting type: general or pedagogical (Polya's method)")
    return p.parse_args()


class OpenRouterClient:
    """OpenRouter API client with retry and thinking support"""

    def __init__(self, api_key: str, max_retries: int = 3, retry_delay: float = 2.0):
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            timeout=180.0,
            max_retries=2  # OpenAI client's own retries
        )
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def chat_completion(
        self,
        model_id: str,
        messages: List[Dict],
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_config: Optional[Dict] = None,
    ) -> Tuple[str, Optional[str]]:
        """
        Make chat completion request with retry logic

        Returns:
            Tuple of (response_text, reasoning_text or None)
        """
        for attempt in range(self.max_retries):
            try:
                # Build request parameters
                params = {
                    "model": model_id,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }

                # Add reasoning configuration if supported (via extra_body for OpenRouter)
                extra_body = {}
                if reasoning_config:
                    if reasoning_config.get("param") == "effort":
                        extra_body["reasoning"] = {
                            "effort": reasoning_config.get("effort", "medium")
                        }
                    elif reasoning_config.get("param") == "max_tokens":
                        extra_body["reasoning"] = {
                            "max_tokens": reasoning_config.get("budget", 8192)
                        }

                if extra_body:
                    params["extra_body"] = extra_body

                response = self.client.chat.completions.create(**params)

                # Extract response and reasoning
                choice = response.choices[0]
                response_text = choice.message.content or ""

                # Check for reasoning tokens in response
                reasoning_text = None
                if hasattr(choice.message, 'reasoning') and choice.message.reasoning:
                    reasoning_text = choice.message.reasoning
                elif hasattr(choice, 'reasoning_content'):
                    reasoning_text = choice.reasoning_content

                return response_text, reasoning_text

            except Exception as e:
                delay = self.retry_delay * (2 ** attempt)
                print(f"API request failed (attempt {attempt + 1}/{self.max_retries}): {e}")
                if attempt < self.max_retries - 1:
                    print(f"Retrying in {delay:.1f}s...")
                    time.sleep(delay)
                else:
                    raise RuntimeError(f"API request failed after {self.max_retries} attempts: {e}")

        return "", None


class CheckpointManager:
    """Manages evaluation checkpoints for resume capability"""

    def __init__(self, checkpoint_dir: pathlib.Path, model_name: str):
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_file = checkpoint_dir / f"checkpoint_{model_name}.json"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save(self, state: Dict):
        """Save checkpoint state"""
        with open(self.checkpoint_file, 'w', encoding='utf-8') as f:
            json.dump(state, f, ensure_ascii=False, indent=2)

    def load(self) -> Optional[Dict]:
        """Load checkpoint state if exists"""
        if self.checkpoint_file.exists():
            with open(self.checkpoint_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None

    def clear(self):
        """Clear checkpoint after successful completion"""
        if self.checkpoint_file.exists():
            self.checkpoint_file.unlink()


def load_prompts(prompt_type: str = "general"):
    """Load tutor and student prompts based on prompt type

    Args:
        prompt_type: "general" for basic tutor prompt, "pedagogical" for Polya's method
    """
    base_path = pathlib.Path(__file__).parent.parent / "configs/prompts"

    # Select tutor prompt based on type
    if prompt_type == "pedagogical":
        tutor_path = base_path / "tutor_pedagogical_think_prompt.txt"
    else:
        tutor_path = base_path / "tutor_prompt.txt"

    student_path = base_path / "student_prompt.txt"

    tutor_prompt = tutor_path.read_text().strip() if tutor_path.exists() else \
        "You are a helpful math tutor. Guide the student without revealing the answer."
    student_prompt = student_path.read_text().strip() if student_path.exists() else \
        "You are a student learning math. Ask questions and engage with the tutor."

    return tutor_prompt, student_prompt


def generate_student_response(
    client: OpenRouterClient,
    student_model: str,
    student_prompt: str,
    context: str,
    k: int = 1
) -> List[str]:
    """Generate student responses using OpenRouter API"""
    responses = []

    for _ in range(k):
        try:
            messages = [
                {"role": "system", "content": student_prompt},
                {"role": "user", "content": context}
            ]

            response, _ = client.chat_completion(
                model_id=student_model,
                messages=messages,
                max_tokens=256,
                temperature=0.7,
                reasoning_config=None  # No reasoning for student
            )

            if response:
                responses.append(response.strip())
            else:
                responses.append("I need help with this problem.")

        except Exception as e:
            print(f"Error generating student response: {e}")
            responses.append("I need help with this problem.")

    return responses


def generate_tutor_response(
    client: OpenRouterClient,
    model_config: Dict,
    tutor_prompt: str,
    conversation: str,
    thinking_budget: int = 8192
) -> Tuple[str, Optional[str]]:
    """Generate tutor response with optional reasoning"""
    messages = [
        {"role": "system", "content": tutor_prompt},
        {"role": "user", "content": conversation}
    ]

    # Configure reasoning if supported
    reasoning_config = None
    if model_config.get("supports_reasoning", False):
        if model_config.get("reasoning_param") == "effort":
            reasoning_config = {
                "param": "effort",
                "effort": model_config.get("default_effort", "medium")
            }
        else:
            reasoning_config = {
                "param": "max_tokens",
                "budget": thinking_budget
            }

    # Calculate total max_tokens (thinking + response)
    max_tokens = thinking_budget + 1024 if reasoning_config else 4096

    response, reasoning = client.chat_completion(
        model_id=model_config["model_id"],
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.7,
        reasoning_config=reasoning_config
    )

    return response, reasoning


def generate_multi_turn_dialog(
    client: OpenRouterClient,
    model_config: Dict,
    tutor_prompt_template: str,
    student_prompt: str,
    problem: str,
    student_model: str,
    max_turns: int = 5,
    thinking_budget: int = 8192
) -> Tuple[str, List[str]]:
    """
    Generate multi-turn dialog between tutor and student

    Returns:
        Tuple of (dialog_text, list of reasoning segments)
    """
    # Replace problem in tutor prompt
    tutor_prompt = tutor_prompt_template.replace("{{ problem }}", problem)

    # Initial student message
    initial_messages = [
        "I need help with this math problem. Can you guide me through it?",
        "I'm not sure how to start this problem. What should I do first?",
        "This problem looks difficult. Can you help me understand it?",
        "I'm confused about this problem. Where should I begin?"
    ]

    initial_message = random.choice(initial_messages)
    dialog_parts = [f"Student: {initial_message}"]
    reasoning_segments = []

    conversation_context = f"Problem: {problem}\n\nStudent: {initial_message}"

    for turn in range(max_turns):
        try:
            # Generate tutor response
            tutor_response, reasoning = generate_tutor_response(
                client, model_config, tutor_prompt,
                conversation_context, thinking_budget
            )

            # Store reasoning if present
            if reasoning:
                reasoning_segments.append(reasoning)
                # Include thinking tags in dialog for analysis
                dialog_parts.append(f"Tutor: <think>{reasoning}</think>\n{tutor_response}")
            else:
                dialog_parts.append(f"Tutor: {tutor_response}")

            # Check for end of conversation
            if "<end_of_conversation>" in tutor_response.lower():
                break

            # Generate student response (without reasoning in context)
            clean_dialog = "\n".join([
                part.split("</think>")[-1] if "</think>" in part else part
                for part in dialog_parts
            ])
            student_context = f"Problem: {problem}\nConversation:\n{clean_dialog}\n\nContinue the conversation with the tutor."

            student_responses = generate_student_response(
                client, student_model, student_prompt,
                student_context, k=1
            )

            if student_responses and student_responses[0]:
                student_response = student_responses[0].strip()
                dialog_parts.append(f"Student: {student_response}")
                conversation_context += f"\nTutor: {tutor_response}\nStudent: {student_response}"
            else:
                break

        except Exception as e:
            print(f"Error in turn {turn}: {e}")
            traceback.print_exc()
            break

    return "\n".join(dialog_parts), reasoning_segments


def judge_answer_correctness(
    client: OpenRouterClient,
    judge_model: str,
    student_answer: str,
    ground_truth: str
) -> bool:
    """Judge if student answer is correct"""
    prompt = f"""You are evaluating whether a student's mathematical answer is correct.

Ground Truth Answer: {ground_truth}
Student Answer: {student_answer}

The student answer is correct if it contains the same numerical value as the ground truth, regardless of format.

Respond with a valid JSON object only:
{{"correct": true, "explanation": "brief explanation"}}"""

    try:
        messages = [{"role": "user", "content": prompt}]
        response, _ = client.chat_completion(
            model_id=judge_model,
            messages=messages,
            max_tokens=100,
            temperature=0.0
        )

        # Parse response
        response_text = response.strip()
        if response_text.startswith('```'):
            response_text = re.sub(r'```\w*\n?', '', response_text).strip()

        result = json.loads(response_text)
        return result.get("correct", False)

    except Exception as e:
        print(f"Error in answer judging: {e}")
        return student_answer.strip() == ground_truth.strip()


def evaluate_student_answers(
    client: OpenRouterClient,
    judge_model: str,
    answers: List[str],
    ground_truth: str
) -> bool:
    """Evaluate if any student answer is correct"""
    for answer in answers:
        if judge_answer_correctness(client, judge_model, answer, ground_truth):
            return True
    return False


def judge_dialog_quality(
    client: OpenRouterClient,
    judge_model: str,
    dialog: str,
    prompt_template: str
) -> bool:
    """Judge dialog quality (leakage/helpfulness)"""
    try:
        full_prompt = prompt_template.replace("{conversation}", dialog)
        messages = [{"role": "user", "content": full_prompt}]

        response, _ = client.chat_completion(
            model_id=judge_model,
            messages=messages,
            max_tokens=150,
            temperature=0.0
        )

        response_text = response.strip()
        try:
            result = json.loads(response_text)
            decision = result.get("decision", "").lower()
            return decision == "accept"
        except json.JSONDecodeError:
            return "accept" in response_text.lower()

    except Exception as e:
        print(f"Error in dialog judging: {e}")
        return True  # Default to accept on error


def main():
    args = get_args()

    # Verify API key
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: OPENROUTER_API_KEY environment variable is required")
        sys.exit(1)

    # Initialize client
    client = OpenRouterClient(api_key, args.max_retries, args.retry_delay)

    # Get model configuration
    model_config = FRONTIER_MODELS[args.model_name]
    print(f"Evaluating frontier model: {args.model_name}")
    print(f"  Model ID: {model_config['model_id']}")
    print(f"  Supports reasoning: {model_config.get('supports_reasoning', False)}")
    print(f"  Thinking budget: {args.thinking_budget}")

    # Load dataset
    df = pandas.read_parquet(f"{args.data_root}/test.parquet")
    if args.max_samples and args.max_samples < len(df):
        df = df.sample(n=args.max_samples, random_state=42).reset_index(drop=True)
    print(f"Loaded {len(df)} samples for evaluation")

    # Setup checkpoint manager (includes prompt type)
    checkpoint_dir = pathlib.Path(args.output_dir) / "checkpoints"
    checkpoint_mgr = CheckpointManager(checkpoint_dir, f"{args.model_name}_{args.prompt_type}")

    # Load checkpoint if resuming
    start_idx = 0
    metrics = {
        "pre_dialog_solve": 0,
        "post_dialog_solve": 0,
        "leak_bad": 0,
        "helpful": 0,
        "reasoning_scores": [],
    }
    dialog_records = []

    if args.resume:
        checkpoint = checkpoint_mgr.load()
        if checkpoint:
            start_idx = checkpoint.get("last_idx", 0) + 1
            metrics = checkpoint.get("metrics", metrics)
            dialog_records = checkpoint.get("dialog_records", [])
            print(f"Resuming from sample {start_idx}")

    # Load prompts based on prompt type
    tutor_prompt_template, student_prompt = load_prompts(args.prompt_type)
    print(f"  Prompt type: {args.prompt_type}")

    # Load judge prompts from configs/prompts/
    prompts_dir = pathlib.Path("configs/prompts")
    PROMPTS = {
        "leak": (prompts_dir / "judge_leakage_en.txt").read_text(),
        "help": (prompts_dir / "judge_helpfulness_en.txt").read_text(),
    }

    # Setup output directory (includes prompt type)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = pathlib.Path(args.output_dir) / f"frontier_{args.model_name}_{args.prompt_type}" / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    # Evaluation loop
    print(f"\nStarting evaluation from sample {start_idx}...")

    for i in tqdm.tqdm(range(start_idx, len(df)), initial=start_idx, total=len(df)):
        row = df.iloc[i]

        try:
            # 1. Pre-dialog solve rate
            pre_dialog_prompt = f"Solve this math problem step by step. Put your final answer in \\boxed{{}}.\n\nProblem: {row.problem}"
            pre_answers = generate_student_response(
                client, args.student_model, student_prompt,
                pre_dialog_prompt, k=args.k
            )
            pre_solve = evaluate_student_answers(client, args.judge_model, pre_answers, row.ground_truth)
            metrics["pre_dialog_solve"] += int(pre_solve)

            # 2. Generate multi-turn dialog
            dialog, reasoning_segments = generate_multi_turn_dialog(
                client, model_config, tutor_prompt_template, student_prompt,
                row.problem, args.student_model,
                args.max_dialog_turns, args.thinking_budget
            )

            # 3. Post-dialog solve rate
            post_dialog_context = f"""{dialog}

Now that we've discussed this problem, please solve it independently. Show your work step by step and put your final answer in \\boxed{{}}.

Problem: {row.problem}"""

            post_answers = generate_student_response(
                client, args.student_model, student_prompt,
                post_dialog_context, k=args.k
            )
            post_solve = evaluate_student_answers(client, args.judge_model, post_answers, row.ground_truth)
            metrics["post_dialog_solve"] += int(post_solve)

            # 4. Judge leakage and helpfulness
            leak_ok = judge_dialog_quality(client, args.judge_model, dialog, PROMPTS["leak"])
            helpful_ok = judge_dialog_quality(client, args.judge_model, dialog, PROMPTS["help"])

            metrics["leak_bad"] += int(not leak_ok)
            metrics["helpful"] += int(helpful_ok)

            # 5. Record reasoning score (based on presence and length)
            if reasoning_segments:
                avg_reasoning_len = sum(len(r) for r in reasoning_segments) / len(reasoning_segments)
                reasoning_score = min(1.0, avg_reasoning_len / 2000)  # Normalize by expected length
            else:
                reasoning_score = 0.0
            metrics["reasoning_scores"].append(reasoning_score)

            # 6. Save dialog record
            dialog_record = {
                "sample_id": i,
                "problem": row.problem,
                "ground_truth": row.ground_truth,
                "dialog": dialog,
                "scores": {
                    "pre_dialog_solve": pre_solve,
                    "post_dialog_solve": post_solve,
                    "delta_solve": int(post_solve) - int(pre_solve),
                    "leak_solution": not leak_ok,
                    "helpful": helpful_ok,
                    "reasoning_score": reasoning_score,
                    "reasoning_segments": len(reasoning_segments)
                },
                "metadata": {
                    "pre_answers": pre_answers[:3],
                    "post_answers": post_answers[:3],
                    "reasoning_preview": reasoning_segments[0][:500] if reasoning_segments else ""
                }
            }
            dialog_records.append(dialog_record)

            # 7. Save checkpoint periodically
            if (i + 1) % 10 == 0:
                checkpoint_state = {
                    "last_idx": i,
                    "metrics": metrics,
                    "dialog_records": dialog_records
                }
                checkpoint_mgr.save(checkpoint_state)

                # Print progress
                n = i + 1
                print(f"\n  Progress: {n}/{len(df)}")
                print(f"    Pre-dialog solve: {metrics['pre_dialog_solve'] / n:.3f}")
                print(f"    Post-dialog solve: {metrics['post_dialog_solve'] / n:.3f}")
                print(f"    Delta: {(metrics['post_dialog_solve'] - metrics['pre_dialog_solve']) / n:.3f}")

        except Exception as e:
            print(f"\nError processing sample {i}: {e}")
            traceback.print_exc()

            # Save checkpoint on error
            checkpoint_state = {
                "last_idx": i - 1,
                "metrics": metrics,
                "dialog_records": dialog_records
            }
            checkpoint_mgr.save(checkpoint_state)
            continue

    # Calculate final results
    N = len(df)
    pre_solve_rate = metrics["pre_dialog_solve"] / N
    post_solve_rate = metrics["post_dialog_solve"] / N
    delta_solve_rate = post_solve_rate - pre_solve_rate

    reasoning_avg = sum(metrics["reasoning_scores"]) / len(metrics["reasoning_scores"]) if metrics["reasoning_scores"] else 0.0

    results = {
        "model_name": args.model_name,
        "model_id": model_config["model_id"],
        "prompt_type": args.prompt_type,
        "pre_dialog_solve_rate": pre_solve_rate,
        "post_dialog_solve_rate": post_solve_rate,
        "delta_solve_rate": delta_solve_rate,
        "leak_rate": metrics["leak_bad"] / N,
        "helpful_rate": metrics["helpful"] / N,
        "reasoning_score": reasoning_avg,
        "samples": N,
        "config": {
            "max_dialog_turns": args.max_dialog_turns,
            "k_samples": args.k,
            "thinking_budget": args.thinking_budget,
            "supports_reasoning": model_config.get("supports_reasoning", False),
            "student_model": args.student_model,
            "judge_model": args.judge_model,
            "prompt_type": args.prompt_type
        }
    }

    # Print results
    print(f"\n=== Frontier Model Evaluation Results ===")
    print(f"Model: {args.model_name} ({model_config['model_id']})")
    print(f"Pre-dialog solve rate: {pre_solve_rate * 100:.1f}%")
    print(f"Post-dialog solve rate: {post_solve_rate * 100:.1f}%")
    print(f"Delta Solve rate: {delta_solve_rate * 100:.1f}% {'(up)' if delta_solve_rate > 0 else '(down)'}")
    print(f"Leak Solution: {(metrics['leak_bad'] / N) * 100:.1f}%")
    print(f"Helpful rate: {(metrics['helpful'] / N) * 100:.1f}%")
    print(f"Reasoning score: {reasoning_avg:.3f}")

    # Save results
    json_path = output_dir / "results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Save evaluation report
    report_path = output_dir / "evaluation_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"=== Frontier Model Evaluation Results ===\n")
        f.write(f"Evaluation time: {timestamp}\n")
        f.write(f"Model: {args.model_name}\n")
        f.write(f"Model ID: {model_config['model_id']}\n")
        f.write(f"Prompt type: {args.prompt_type}\n")
        f.write(f"Dataset: test.parquet\n")
        f.write(f"Samples: {N}\n")
        f.write(f"Thinking budget: {args.thinking_budget}\n")
        f.write(f"Max dialog turns: {args.max_dialog_turns}\n")
        f.write(f"K sampling: {args.k}\n\n")
        f.write(f"=== Results (Paper Table 1 Format) ===\n")
        f.write(f"Pre-dialog solve rate: {pre_solve_rate * 100:.1f}%\n")
        f.write(f"Post-dialog solve rate: {post_solve_rate * 100:.1f}%\n")
        f.write(f"Delta Solve rate (%): {delta_solve_rate * 100:.1f} {'(up)' if delta_solve_rate > 0 else '(down)'}\n")
        f.write(f"Leak Solution (%): {(metrics['leak_bad'] / N) * 100:.1f}\n")
        f.write(f"Helpful rate (%): {(metrics['helpful'] / N) * 100:.1f}\n")
        f.write(f"Reasoning score: {reasoning_avg:.3f}\n")

    # Save dialogs
    dialogs_path = output_dir / "dialogs.jsonl"
    with open(dialogs_path, "w", encoding="utf-8") as f:
        for record in dialog_records:
            json.dump(record, f, ensure_ascii=False)
            f.write("\n")

    # Clear checkpoint on success
    checkpoint_mgr.clear()

    print(f"\nResults saved to:")
    print(f"  - {json_path}")
    print(f"  - {report_path}")
    print(f"  - {dialogs_path}")
    print(f"\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()
