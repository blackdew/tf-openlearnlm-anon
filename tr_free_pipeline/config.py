"""
Configuration loader for training-free prompt optimization pipeline.

Supports both GEPA and ACE optimization methods.
Loads YAML config and provides typed access to settings.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class TutorConfig:
    provider: str = "openrouter"  # openrouter | openai | vllm
    model: str = "qwen/qwen2.5-7b-instruct"  # nothink default; thinking → qwen/qwen3-8b
    base_url: str | None = None  # vllm: e.g. "http://localhost:8000/v1"
    temperature: float = 0.8
    max_tokens: int = 256


@dataclass
class StudentConfig:
    provider: str = "openrouter"  # openrouter | openai | vllm
    model: str = "meta-llama/llama-3.1-8b-instruct"
    base_url: str | None = None  # vllm: e.g. "http://localhost:8001/v1"
    temperature: float = 0.7
    max_tokens: int = 512


@dataclass
class RewardConfig:
    prompts_dir: str = "configs/prompts"
    lambda_penalty: float = 0.75  # deprecated: kept for backward compat, ignored by calculator
    k_samples: int = 8
    judge_model: str = "gpt-4o-mini"
    api_provider: str = "openrouter"


@dataclass
class ReflectionConfig:
    model: str = "openai/gpt-4o"
    prompt_template_path: str | None = None


@dataclass
class OptimizationConfig:
    method: str = "gepa"  # gepa|ace|opro|evoprompt|textgrad|miprov2|tf_grpo|sokrat
    max_metric_calls: int = 500
    reflection_minibatch_size: int = 3
    candidate_selection: str = "pareto"
    frontier_type: str = "objective"
    use_merge: bool = True
    max_merge_invocations: int = 5
    skip_perfect_score: bool = True
    ace_epochs: int = 1  # ACE-specific: number of reflection epochs
    evoprompt_population_size: int = 5  # EvoPrompt-specific: population size
    early_stop_patience: int = 15  # Stop if no improvement for N iterations
    seed: int = 42


@dataclass
class DataConfig:
    train_path: str = "data/bigmath_train.parquet"
    eval_path: str = "data/bigmath_eval.parquet"
    max_train_problems: int | None = 500
    ace_max_train_problems: int | None = None  # ACE-specific: override for trainset size
    max_eval_problems: int | None = None


@dataclass
class DialogConfig:
    max_turns: int = 5
    thinking_budget: int | None = None  # Limit reasoning tokens (OpenRouter reasoning.max_tokens)


@dataclass
class GEPAConfig:
    tutor: TutorConfig = field(default_factory=TutorConfig)
    student: StudentConfig = field(default_factory=StudentConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    reflection: ReflectionConfig = field(default_factory=ReflectionConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    data: DataConfig = field(default_factory=DataConfig)
    dialog: DialogConfig = field(default_factory=DialogConfig)
    enable_thinking: bool = False
    reward_thinking: bool = False
    seed_prompt_path: str = "configs/prompts/tutor_prompt.txt"
    student_prompt_path: str = "configs/prompts/student_prompt.txt"
    run_dir: str = "runs/gepa"


def load_config(config_path: str | Path) -> GEPAConfig:
    """Load GEPA config from a YAML file."""
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    config = GEPAConfig()

    if not raw:
        return config

    # Tutor
    if "tutor" in raw:
        config.tutor = TutorConfig(**{
            k: v for k, v in raw["tutor"].items()
            if k in TutorConfig.__dataclass_fields__
        })

    # Student
    if "student" in raw:
        config.student = StudentConfig(**{
            k: v for k, v in raw["student"].items()
            if k in StudentConfig.__dataclass_fields__
        })

    # Reward
    if "reward" in raw:
        config.reward = RewardConfig(**{
            k: v for k, v in raw["reward"].items()
            if k in RewardConfig.__dataclass_fields__
        })

    # Reflection
    if "reflection" in raw:
        config.reflection = ReflectionConfig(**{
            k: v for k, v in raw["reflection"].items()
            if k in ReflectionConfig.__dataclass_fields__
        })

    # Optimization
    if "optimization" in raw:
        config.optimization = OptimizationConfig(**{
            k: v for k, v in raw["optimization"].items()
            if k in OptimizationConfig.__dataclass_fields__
        })

    # Data
    if "data" in raw:
        config.data = DataConfig(**{
            k: v for k, v in raw["data"].items()
            if k in DataConfig.__dataclass_fields__
        })

    # Dialog
    if "dialog" in raw:
        config.dialog = DialogConfig(**{
            k: v for k, v in raw["dialog"].items()
            if k in DialogConfig.__dataclass_fields__
        })

    # Top-level fields
    for key in ["enable_thinking", "reward_thinking", "seed_prompt_path",
                 "student_prompt_path", "run_dir"]:
        if key in raw:
            setattr(config, key, raw[key])

    return config
