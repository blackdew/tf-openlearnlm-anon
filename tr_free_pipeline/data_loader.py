"""
Data loader for GEPA pipeline.

Loads math problems from parquet/JSON datasets.
Produces DataInst dicts for the GEPA adapter.
"""

import random
from pathlib import Path
from typing import Any

import pandas as pd


# DataInst type for our pipeline: a dict with problem, solution, and metadata
DataInst = dict[str, Any]


def load_dataset(
    data_path: str | Path,
    max_problems: int | None = None,
    seed: int = 42,
    **kwargs,
) -> list[DataInst]:
    """Load math problems from a parquet or JSON file.

    Args:
        data_path: Path to parquet or JSON file with math problems.
        max_problems: Maximum number of problems to load.
        seed: Random seed for reproducibility.

    Returns:
        List of DataInst dicts, each containing:
        - problem: str (the math question)
        - solution: str (the correct answer)
        - source: str (dataset source identifier)
        - index: int
    """
    data_path = Path(data_path)
    rng = random.Random(seed)

    # Load problems
    if data_path.suffix == ".parquet":
        df = pd.read_parquet(data_path)
    elif data_path.suffix == ".json":
        df = pd.read_json(data_path)
    else:
        raise ValueError(f"Unsupported data format: {data_path.suffix}")

    if max_problems:
        df = df.head(max_problems)

    # Build DataInst list
    dataset: list[DataInst] = []
    for idx, row in df.iterrows():
        # Extract problem and solution (support multiple column names)
        problem = row.get("question", row.get("problem", row.get("prompt", "")))
        solution = row.get("answer", row.get("solution", row.get("ground_truth", "")))

        # Extract numeric answer if GSM8K format (contains ####)
        if "####" in str(solution):
            solution = str(solution).split("####")[-1].strip()

        dataset.append({
            "problem": str(problem),
            "solution": str(solution),
            "source": row.get("source", "unknown"),
            "index": int(idx),
        })

    return dataset
