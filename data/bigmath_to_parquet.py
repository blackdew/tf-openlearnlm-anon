#!/usr/bin/env python
"""Convert BigMath JSONL to parquet.

Adds a problem_id field for run tracking, preserves the metadata fields
required downstream (solve_rate, domain, source), and pre-formats the
tutor system prompt in Qwen chat template form so the parquet rows can
feed verL-style reward managers directly.
"""
import argparse, json, os, pyarrow as pa, pyarrow.parquet as pq, tqdm, pathlib

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--raw_jsonl", required=True)
    p.add_argument("--out_file",  required=True)
    return p.parse_args()

def load_tutor_prompt():
    """Load configs/prompts/tutor_prompt.txt or fall back to a default."""
    script_dir = pathlib.Path(__file__).parent.parent
    prompt_path = script_dir / "configs/prompts/tutor_prompt.txt"
    if prompt_path.exists():
        return prompt_path.read_text().strip()
    return "You are a helpful math tutor. Guide the student without revealing the answer."

def build_qwen_prompt(problem: str, tutor_prompt_template: str) -> str:
    """Wrap the tutor system prompt + problem in a Qwen chat template."""
    system_prompt = tutor_prompt_template.replace("{{ problem }}", problem)
    chat_prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\nProblem: {problem}<|im_end|>\n<|im_start|>assistant\n"
    return chat_prompt

def main():
    args = get_args()
    tutor_prompt_template = load_tutor_prompt()

    rows = []
    with open(args.raw_jsonl, encoding="utf-8") as f:
        for idx, line in enumerate(tqdm.tqdm(f, desc="Read BigMath")):
            j = json.loads(line)
            problem = j["problem"].strip()
            prompt = build_qwen_prompt(problem, tutor_prompt_template)

            rows.append({
                "problem_id":   idx,
                "problem":      problem,
                "ground_truth": j["ground_truth"].strip(),
                "prompt":       prompt,
                "dialog":       j.get("dialog", ""),
                "solve_rate":   j.get("solve_rate", 0.0),
                "domain":       j.get("domain", "unknown"),
                "source":       j.get("source", "BigMath"),
                "reward_model": {"ground_truth": j["ground_truth"].strip()},  # Required by verL's NaiveRewardManager
            })
    os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), args.out_file)
    print(f"Saved {len(rows):,} rows -> {args.out_file}")
    print(f"Example prompt structure:")
    print("="*50)
    print(rows[0]["prompt"])
    print("="*50)
    print(f"Average solve rate: {sum(row['solve_rate'] for row in rows) / len(rows):.1%}")

if __name__ == "__main__":
    main()
