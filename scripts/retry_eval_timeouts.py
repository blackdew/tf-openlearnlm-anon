#!/usr/bin/env python3
"""
Retry timed-out dialogs in eval_general/trajectories.json.

Resumes from the point of failure — reuses existing dialog turns
and continues from where the timeout occurred.

- Tutor: vLLM local (no timeout)
- Student: OpenRouter (llama-3.1-8b)

Usage:
    # Retry think methods (Qwen3 on vLLM)
    python3 scripts/retry_eval_timeouts.py \
        --tutor_provider vllm --tutor_model Qwen/Qwen3-8B \
        --filter think --max_workers 5

    # Retry nothink methods (Qwen2.5 on vLLM)
    python3 scripts/retry_eval_timeouts.py \
        --tutor_provider vllm --tutor_model Qwen/Qwen2.5-7B-Instruct \
        --filter nothink --max_workers 5

    # Dry run
    python3 scripts/retry_eval_timeouts.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI


def find_eval_dirs(runs_dirs: list[str], filter_str: str | None = None,
                   method: str | None = None) -> list[Path]:
    results = []
    for runs_dir in runs_dirs:
        for method_dir in sorted(Path(runs_dir).iterdir()):
            if not method_dir.is_dir():
                continue
            if method and method_dir.name != method:
                continue
            if filter_str:
                if filter_str == "nothink" and "_nothink" not in method_dir.name:
                    continue
                if filter_str == "think" and "_nothink" in method_dir.name:
                    continue
            traj_file = method_dir / "eval_general" / "trajectories.json"
            if traj_file.exists():
                results.append(method_dir)
    return results


def get_config_for_method(method_dir: Path) -> dict | None:
    for ts_dir in sorted(method_dir.iterdir()):
        if not ts_dir.is_dir() or ts_dir.name == "eval_general":
            continue
        cfg_file = ts_dir / "config_snapshot.json"
        if cfg_file.exists():
            return json.load(open(cfg_file))
    return None


def get_prompt_for_method(method_dir: Path) -> str | None:
    for ts_dir in sorted(method_dir.iterdir()):
        if not ts_dir.is_dir() or ts_dir.name == "eval_general":
            continue
        for f in sorted(ts_dir.glob("best_tutor_prompt_*.txt")):
            return f.read_text()
    return None


def resume_dialog(
    item: dict,
    tutor_client: OpenAI,
    student_client: OpenAI,
    tutor_model: str,
    student_model: str,
    tutor_prompt: str,
    student_prompt_template: str,
    max_turns: int = 5,
    tutor_temperature: float = 0.8,
    tutor_max_tokens: int = 384,
    student_temperature: float = 0.7,
    student_max_tokens: int = 512,
    thinking_budget: int | None = None,
) -> dict:
    """Resume a timed-out dialog from where it left off."""
    problem = item["problem"]
    solution = item["solution"]

    # Format prompts
    tutor_sys = tutor_prompt.replace("{{ problem }}", problem).replace("{{problem}}", problem)
    student_sys = student_prompt_template.replace("{{ problem }}", problem).replace("{{problem}}", problem) if student_prompt_template else (
        f"You will act as a student in a conversation with a teacher. "
        f"The conversation is about this math problem: {problem}\n"
        f"Let the teacher guide you. Keep responses brief (1-3 sentences)."
    )

    # Start from existing dialog
    dialog = list(item.get("dialog", []))
    all_thinking = list(item.get("all_thinking", []) or [])
    tutor_responses = list(item.get("tutor_responses", []) or [])
    last_thinking = item.get("thinking_content")

    # Figure out which turn we're on and what's needed next
    # Dialog structure: [user, assistant, user, assistant, ...]
    # Full dialog = 10 messages (5 user + 5 assistant)
    # Each "turn" = 1 tutor response + 1 student response (except last turn = tutor only)

    current_turn = len(tutor_responses)  # how many tutor responses we already have

    # If dialog ends with user message, we need a tutor response next
    # If dialog ends with assistant message, we need a student response next
    need_tutor_next = len(dialog) == 0 or dialog[-1]["role"] == "user"

    for turn in range(current_turn, max_turns):
        if need_tutor_next:
            # --- Tutor turn ---
            tutor_messages = [{"role": "system", "content": tutor_sys}]
            tutor_messages.extend(dialog)

            try:
                create_kwargs = dict(
                    model=tutor_model,
                    messages=tutor_messages,
                    temperature=tutor_temperature,
                    max_tokens=tutor_max_tokens,
                )
                if thinking_budget is not None:
                    create_kwargs["extra_body"] = {
                        "reasoning": {"max_tokens": thinking_budget}
                    }
                response = tutor_client.chat.completions.create(**create_kwargs)
                tutor_content = response.choices[0].message.content or ""
            except Exception as e:
                return _build_result(item, dialog, last_thinking, all_thinking,
                                     tutor_responses, f"Tutor API error at turn {turn}: {e}")

            # Extract thinking content
            think_match = re.search(r"<think>(.*?)</think>", tutor_content, re.DOTALL)
            if think_match:
                last_thinking = think_match.group(1).strip()
                all_thinking.append(last_thinking)
                visible_response = re.sub(r"<think>.*?</think>", "", tutor_content, flags=re.DOTALL).strip()
            else:
                visible_response = tutor_content

            tutor_responses.append(visible_response)
            dialog.append({"role": "assistant", "content": tutor_content})

        need_tutor_next = True  # after first iteration, always need tutor next

        # --- Student turn (skip on last turn) ---
        if turn < max_turns - 1:
            # Filter thinking from dialog for student
            student_dialog = []
            for msg in dialog:
                if msg["role"] == "assistant":
                    cleaned = re.sub(r"<think>.*?</think>", "", msg["content"], flags=re.DOTALL).strip()
                    student_dialog.append({"role": "assistant", "content": cleaned})
                else:
                    student_dialog.append(msg)

            student_messages = [{"role": "system", "content": student_sys}]
            student_messages.extend(student_dialog)

            try:
                response = student_client.chat.completions.create(
                    model=student_model,
                    messages=student_messages,
                    temperature=student_temperature,
                    max_tokens=student_max_tokens,
                )
                student_content = response.choices[0].message.content or ""
            except Exception as e:
                return _build_result(item, dialog, last_thinking, all_thinking,
                                     tutor_responses, f"Student API error at turn {turn}: {e}")

            dialog.append({"role": "user", "content": student_content})

    return _build_result(item, dialog, last_thinking, all_thinking, tutor_responses, None)


def _build_result(item, dialog, last_thinking, all_thinking, tutor_responses, error):
    return {
        "problem": item["problem"],
        "solution": item["solution"],
        "dialog": dialog,
        "thinking_content": last_thinking,
        "all_thinking": all_thinking,
        "tutor_responses": tutor_responses,
        "r_sol": item.get("r_sol", 0),
        "r_leak": item.get("r_leak", 1),
        "r_help": item.get("r_help", 0),
        "r_think": item.get("r_think", 0),
        "r_total": item.get("r_total", 0),
        "helpfulness_criteria": item.get("helpfulness_criteria", {}),
        "thinking_criteria": item.get("thinking_criteria", {}),
        "dialog_error": error,
    }


def main():
    parser = argparse.ArgumentParser(description="Retry timed-out eval dialogs (resume from failure point)")
    parser.add_argument("--tutor_provider", type=str, default="vllm")
    parser.add_argument("--tutor_base_url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--tutor_model", type=str, default=None)
    parser.add_argument("--student_model", type=str, default="meta-llama/llama-3.1-8b-instruct")
    parser.add_argument("--filter", type=str, choices=["nothink", "think"], default=None)
    parser.add_argument("--method", type=str, default=None)
    parser.add_argument("--max_workers", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    runs_dirs = [
        "runs/tf-free-published",
        "runs/tf-free-proposed",
        "runs/tf-free-insight",
        "runs/tf-free-nextgen2",
    ]

    method_dirs = find_eval_dirs(runs_dirs, args.filter, args.method)

    if not method_dirs:
        print("No matching methods found.")
        return

    # Report
    print("=" * 80)
    print("Eval Timeout Retry (Resume Mode)")
    print("=" * 80)
    print(f"Filter: {args.filter or 'all'}")
    print(f"Tutor: {args.tutor_provider} ({args.tutor_model or 'auto'})")
    print(f"Student: OpenRouter ({args.student_model})")
    print(f"Methods: {len(method_dirs)}")
    print(f"Dry run: {args.dry_run}")
    print()

    total_errors = 0
    total_dialogs = 0
    methods_with_errors = []

    for method_dir in method_dirs:
        traj_file = method_dir / "eval_general" / "trajectories.json"
        data = json.load(open(traj_file))
        errors = sum(1 for d in data if d.get("dialog_error"))
        total_dialogs += len(data)
        total_errors += errors
        if errors > 0:
            methods_with_errors.append((method_dir, errors, len(data)))
            print(f"  {method_dir.name:50s} {errors:4d}/{len(data)} ({errors/len(data)*100:.0f}%)")

    print(f"\nTotal: {total_errors}/{total_dialogs} errors ({total_errors/total_dialogs*100:.1f}%)")
    print(f"Methods needing retry: {len(methods_with_errors)}")

    if args.dry_run:
        return

    # Build clients
    if args.tutor_provider == "vllm":
        tutor_client = OpenAI(
            api_key="dummy",
            base_url=args.tutor_base_url,
            timeout=300.0,
        )
    else:
        tutor_client = OpenAI(
            api_key=os.environ.get("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
            timeout=120.0,
        )

    student_client = OpenAI(
        api_key=os.environ.get("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        timeout=120.0,
    )

    # Process each method
    print("\n" + "=" * 80)
    print("Starting retries...")
    print("=" * 80)

    for i, (method_dir, n_errors, n_total) in enumerate(methods_with_errors):
        method_name = method_dir.name
        traj_file = method_dir / "eval_general" / "trajectories.json"
        data = json.load(open(traj_file))
        error_indices = [j for j, d in enumerate(data) if d.get("dialog_error")]

        print(f"\n[{i+1}/{len(methods_with_errors)}] {method_name}: {len(error_indices)} errors")

        # Get config and prompt
        config_data = get_config_for_method(method_dir)
        tutor_prompt = get_prompt_for_method(method_dir)

        if not tutor_prompt:
            print(f"  SKIP: No best_tutor_prompt found")
            continue

        # Determine settings from config
        tutor_model = args.tutor_model
        if not tutor_model:
            if config_data:
                tutor_model = config_data.get("tutor_model", "Qwen/Qwen2.5-7B-Instruct")
            else:
                tutor_model = "Qwen/Qwen3-8B" if "nothink" not in method_name else "Qwen/Qwen2.5-7B-Instruct"

        enable_thinking = config_data.get("enable_thinking", False) if config_data else ("nothink" not in method_name)
        thinking_budget = 1024 if enable_thinking else None
        tutor_max_tokens = 384 if enable_thinking else 256

        student_prompt = ""
        if config_data:
            sp_path = config_data.get("student_prompt_path", "configs/prompts/student_prompt.txt")
            if Path(sp_path).exists():
                student_prompt = Path(sp_path).read_text()

        # Backup
        backup_file = traj_file.with_suffix(".json.bak")
        if not backup_file.exists():
            shutil.copy2(traj_file, backup_file)

        # Retry
        fixed = 0
        retried = 0

        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = {}
            for idx in error_indices:
                future = executor.submit(
                    resume_dialog,
                    data[idx],
                    tutor_client, student_client,
                    tutor_model, args.student_model,
                    tutor_prompt, student_prompt,
                    max_turns=5,
                    tutor_temperature=0.8,
                    tutor_max_tokens=tutor_max_tokens,
                    thinking_budget=thinking_budget,
                )
                futures[future] = idx

            for future in as_completed(futures):
                idx = futures[future]
                try:
                    result = future.result()
                    data[idx] = result
                    retried += 1
                    if not result.get("dialog_error"):
                        fixed += 1
                    if retried % 50 == 0 or retried == len(error_indices):
                        print(f"  Progress: {retried}/{len(error_indices)}, fixed: {fixed}")
                except Exception as e:
                    print(f"  Error idx {idx}: {e}")
                    retried += 1

        print(f"  Done: {retried} retried, {fixed} fixed ({fixed/len(error_indices)*100:.0f}%)")

        # Save
        with open(traj_file, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"  Saved to {traj_file}")

    print("\n" + "=" * 80)
    print("All retries complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
