"""
Optimization logger for training-free prompt optimization pipeline.

Logs per-iteration metrics and dialog rollout samples to JSONL files,
mirroring the rollout logging pattern from the original OpenLearnLM
veRL trainer (_dump_generations).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


class OptimizationLogger:
    """Append-mode JSONL logger for optimization runs.

    Creates two log files in run_dir:
        - optimization_log.jsonl: per-iteration metrics
        - rollouts.jsonl: sampled dialog traces
    """

    def __init__(self, run_dir: str | Path, method: str):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.method = method
        self._opt_path = self.run_dir / "optimization_log.jsonl"
        self._rollout_path = self.run_dir / "rollouts.jsonl"

    def log_iteration(
        self,
        iteration: int,
        current_score: float,
        best_score: float,
        prompt: str,
        *,
        scores_detail: dict[str, float] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Log one optimization iteration."""
        entry: dict[str, Any] = {
            "iteration": iteration,
            "timestamp": datetime.now().isoformat(),
            "method": self.method,
            "current_score": round(current_score, 6),
            "best_score": round(best_score, 6),
            "prompt_length": len(prompt),
            "prompt_snippet": prompt[:200],
        }
        if scores_detail:
            entry["scores_detail"] = scores_detail
        if extra:
            entry.update(extra)
        self._append(self._opt_path, entry)

    def log_rollout(
        self,
        iteration: int,
        problem: str,
        solution: str,
        dialog: list[dict[str, str]],
        scores: dict[str, float],
        prompt: str,
        thinking_content: str | None = None,
    ) -> None:
        """Log a single dialog rollout sample."""
        entry: dict[str, Any] = {
            "iteration": iteration,
            "problem": problem,
            "solution": solution,
            "dialog": dialog,
            "scores": scores,
            "prompt_snippet": prompt[:500],
        }
        if thinking_content:
            entry["thinking_content"] = thinking_content[:500]
        self._append(self._rollout_path, entry)

    @staticmethod
    def _append(path: Path, entry: dict[str, Any]) -> None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
