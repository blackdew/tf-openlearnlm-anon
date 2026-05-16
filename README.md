# Training-Free Prompt Optimization for Pedagogical Math Tutoring

> Author and affiliation information is redacted for double-blind review.

This repository contains the implementation, configurations, and 130
optimization-evolved system prompts that accompany the paper. Instead of
training model weights, we evolve the tutor's system prompt across 26 prompt
optimization methods (7 from prior work + 19 education-specialized).

## What is included

```
prompts/                130 best optimized prompts (26 methods x 5 conditions
                        + manifest.json with provenance per file)
tr_free_pipeline/       core pipeline (dialog simulation, reward, 26 adapters,
                        optimization & evaluation entry points)
reward/                 4-component reward calculator (R_sol, R_leak, R_help, R_think)
evaluation/             frontier-model comparison entry points
configs/gepa/           base + 5 condition + thinking YAML configs (7 total)
                        + reflection template in configs/gepa/prompts/
configs/prompts/        judge, student & tutor prompt templates
data/                   BigMath dataset utilities
scripts/                helper scripts (extract prompts, aggregate results, retry)
tests/                  pytest test for condition-aware adapters
```

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.template .env
# Edit .env and set OPENROUTER_API_KEY (single key works for tutor, student,
# and judge models routed through OpenRouter).
```

Optional: serve tutor / student locally with vLLM instead of OpenRouter; see
the `tutor.provider: vllm` and `student.provider: vllm` switches in
`configs/gepa/base.yaml`.

## 2. Quick test (~30 seconds, no extra data)

Generate one tutor-student dialog using a pre-optimized prompt and print the
reward components. Uses a tiny inline parquet so no dataset download is
required:

```bash
python -c "import pandas as pd; pd.DataFrame([{'problem':'Solve for x: 2x + 5 = 13','solution':'4'}]).to_parquet('/tmp/qtest.parquet')"

python -m tr_free_pipeline.run_evaluation \
    --prompt prompts/proposed/frame_nothink.txt \
    --config configs/gepa/base.yaml \
    --eval_data /tmp/qtest.parquet \
    --max_problems 1
```

Expected output: a header banner, a pre-dialog solve rate, and a `Paper
Metrics` block with ΔSolve / Leak Rate / Helpfulness plus the four reward
components.

## 3. Datasets

Training (BigMath) and out-of-distribution evaluation (OpenLearnLM,
MathTutorBench) data are not bundled and must be downloaded once.

### 3.1 BigMath training data

BigMath is a gated dataset on Hugging Face. Request access at
`https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified`, then:

```bash
huggingface-cli login
huggingface-cli download SynthLabsAI/Big-Math-RL-Verified \
    --repo-type dataset --local-dir data/BigMath
```

The HF distribution ships parquet shards under `data/BigMath/data/`. The
included `data/bigmath_to_parquet.py` reads a JSONL with the BigMath
schema (`problem`, `ground_truth`, `solve_rate`, `domain`, `source`)
and emits a verL-compatible parquet, so first materialize the splits as
JSONL:

```bash
python -c "
import pandas as pd, glob
df = pd.concat(pd.read_parquet(p) for p in glob.glob('data/BigMath/data/*.parquet'))
# Split however the paper specifies (e.g. by solve_rate threshold or held-out IDs).
df.sample(frac=0.95, random_state=0).to_json('data/BigMath/train.jsonl', orient='records', lines=True)
df.drop(df.sample(frac=0.95, random_state=0).index).to_json('data/BigMath/test.jsonl', orient='records', lines=True)
"

python data/bigmath_to_parquet.py \
    --raw_jsonl data/BigMath/train.jsonl \
    --out_file data/bigmath_train.parquet

python data/bigmath_to_parquet.py \
    --raw_jsonl data/BigMath/test.jsonl \
    --out_file data/bigmath_eval.parquet
```

The two output paths are what `configs/gepa/base.yaml` expects under
`data.train_path` and `data.eval_path`.

### 3.2 OOD benchmark data

Both benchmarks are public and ship with the directory layout the code
already references via `materials/...`.

```bash
mkdir -p materials

# OpenLearnLM benchmark (Lee et al.). For the double-blind review
# period we recommend using the anonymous mirror; after acceptance the
# original GitHub release can be substituted in place.
# Anonymous: https://anonymous.4open.science/r/openlearnlm-benchmark-17D4
# (download as zip via the "Download Repository" button, then unzip into
#  materials/openlearnlm-benchmark/)

# MathTutorBench (Macina et al., EMNLP 2025)
git clone https://github.com/eth-lre/mathtutorbench.git materials/mathtutorbench
```

After this, `materials/openlearnlm-benchmark/data/<category>/questions_test.jsonl`
and `materials/mathtutorbench/datasets/mathdial_bridge.json` resolve and the
benchmark commands below work.

## 4. Reproduce optimization

Run any of the 26 supported methods on the BigMath training set:

```bash
python -m tr_free_pipeline.run_optimization \
    --config configs/gepa/base.yaml \
    --method frame
```

`--method` accepts any name from the `SUPPORTED_METHODS` list in
`tr_free_pipeline/run_optimization.py` (each name maps to
`tr_free_pipeline/<name>_adapter.py`, except `gepa` which uses the
base `adapter.py`). The five canonical experimental conditions live in
`configs/gepa/{nothink,think_noreward,think_reward,pedagogical_think_noreward,pedagogical_think_reward}.yaml`,
with `base.yaml` as a `nothink` alias and `thinking.yaml` as the
generic-thinking template.

For a smoke run, override budgets via CLI:

```bash
python -m tr_free_pipeline.run_optimization \
    --config configs/gepa/base.yaml --method frame \
    --max_metric_calls 20 --max_train_problems 5
```

## 5. Reproduce OOD evaluation

```bash
mkdir -p runs/bench_eval

python -m tr_free_pipeline.benchmark_eval \
    --prompt_path prompts/proposed/frame_nothink.txt \
    --benchmark openlearnlm --category skills \
    --output_dir runs/bench_eval/openlearnlm_skills_frame

python scripts/aggregate_benchmark_results.py \
    --results_dir runs/bench_eval
```

Supported benchmarks and categories:

| `--benchmark` | Valid `--category` values |
|---|---|
| `openlearnlm` | `skills`, `content_knowledge`, `pedagogical_knowledge`, `attitude` |
| `mathtutorbench` | `scaffolding`, `pedagogy` |

## 6. Methods

| Origin | Methods |
|---|---|
| Origin | Methods |
|---|---|
| Published (7) | ACE, EvoPrompt, GEPA, MIPROv2, OPRO, TextGrad, TF-GRPO |
| Proposed - main text (5) | ParetoGrad, CondBridge, LeakShield, Frame, MetaBlend |
| Proposed - appendix (14) | Adversarial, AnchorBoost, ContrastOpt, CurriculumOpt, DecompReward, DisCo, DualLoop, HintChain, HintGrad, PopGrad, PrincipleHint, PromptDistill, SokRat, ThinkGuard |

All 26 methods have bundled `prompts/{published,proposed}/<method>_<condition>.txt`
artifacts across the five canonical conditions. The 5 main-text proposed
methods are reported across all four Think conditions in the paper's
Table 1/3; the 14 appendix proposed methods are reported under NoThink
in Table 2.

Each method runs under five conditions:

| Config | Tutor | Thinking | R_think |
|---|---|---|---|
| `nothink` | Qwen2.5-7B-Instruct | off | n/a |
| `think_noreward` | Qwen3-8B | on | excluded |
| `think_reward` | Qwen3-8B | on | included |
| `pedagogical_think_noreward` | Qwen3-8B | on (pedagogical seed) | excluded |
| `pedagogical_think_reward` | Qwen3-8B | on (pedagogical seed) | included |

## 7. Models

| Role | Default model | Provider |
|---|---|---|
| Tutor (NoThink) | Qwen2.5-7B-Instruct | OpenRouter / vLLM |
| Tutor (Think) | Qwen3-8B | OpenRouter / vLLM |
| Student | Llama-3.1-8B-Instruct | OpenRouter / vLLM |
| Reward judge | GPT-4o-mini | OpenRouter |
| Reflection (optimization) | GPT-4o | OpenRouter |

## 8. Tests

```bash
python -m pytest tests/
```

## 9. License

MIT - see [LICENSE](LICENSE). Copyright is redacted for double-blind review;
it will be replaced with the author list after acceptance.
