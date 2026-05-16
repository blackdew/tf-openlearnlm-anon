#!/bin/bash
# =============================================================================
# OOD Benchmark Evaluation: 27 prompts × 6 benchmarks = 162 eval runs
#
# Evaluates nothink best prompts + baseline on:
#   OpenLearnLM: skills(500), content_knowledge(193), pedagogical_knowledge(227), attitude(14)
#   MathTutorBench: scaffolding(200), pedagogy(200)
#
# Usage:
#   bash scripts/run_benchmark_eval.sh              # full run
#   bash scripts/run_benchmark_eval.sh --dry-run     # print commands only
#   bash scripts/run_benchmark_eval.sh --test        # 5 items per benchmark
# =============================================================================

set -euo pipefail

cd "$(dirname "$0")/.."

DRY_RUN=false
TEST_MODE=false
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=true ;;
        --test) TEST_MODE=true ;;
    esac
done

OUTPUT_BASE="runs/benchmark_eval"
TUTOR_MODEL="openrouter/qwen/qwen-2.5-7b-instruct"
JUDGE_MODEL="openrouter/openai/gpt-4o-mini"
MAX_WORKERS=10

# Sampling limits
if [ "$TEST_MODE" = true ]; then
    SKILLS_MAX=5
    CK_MAX=5
    PK_MAX=5
    ATT_MAX=5
    MTB_SCAFF_MAX=5
    MTB_PED_MAX=5
else
    SKILLS_MAX=500
    CK_MAX=0        # 193 total → use all
    PK_MAX=0         # 227 total → use all
    ATT_MAX=0        # 14 total → use all
    MTB_SCAFF_MAX=200
    MTB_PED_MAX=200
fi

# ── Prompt definitions ──────────────────────────────────────────────────────
# Format: "METHOD_NAME|PROMPT_PATH"

BASELINE_PROMPT="baseline|configs/prompts/tutor_prompt.txt"

PUBLISHED_PROMPTS=(
    "ace_nothink|runs/tf-free-published/ace_nothink/20260310_152914_n100/best_tutor_prompt_20260310_204301.txt"
    "evoprompt_nothink|runs/tf-free-published/evoprompt_nothink/20260312_110907_n100/best_tutor_prompt_20260312_121450.txt"
    "gepa_nothink|runs/tf-free-published/gepa_nothink/20260310_104856_n100/best_tutor_prompt_20260310_110850.txt"
    "miprov2_nothink|runs/tf-free-published/miprov2_nothink/20260313_002322_n100/best_tutor_prompt_20260313_011600.txt"
    "opro_nothink|runs/tf-free-published/opro_nothink/20260312_074019_n100/best_tutor_prompt_20260312_075514.txt"
    "textgrad_nothink|runs/tf-free-published/textgrad_nothink/20260312_190403_n100/best_tutor_prompt_20260312_195616.txt"
    "tf_grpo_nothink|runs/tf-free-published/tf_grpo_nothink/20260313_065612_n100/best_tutor_prompt_20260313_074913.txt"
)

PROPOSED_PROMPTS=(
    "adversarial_nothink|runs/tf-free-proposed/adversarial_nothink/20260317_191941_n100/best_tutor_prompt_20260317_211946.txt"
    "condbridge_nothink|runs/tf-free-proposed/condbridge_nothink/20260315_130936_n100/best_tutor_prompt_20260315_134829.txt"
    "curriculumopt_nothink|runs/tf-free-proposed/curriculumopt_nothink/20260315_095005_n100/best_tutor_prompt_20260315_100810.txt"
    "disco_nothink|runs/tf-free-proposed/disco_nothink/20260314_003220_n100/best_tutor_prompt_20260314_011013.txt"
    "dualloop_nothink|runs/tf-free-proposed/dualloop_nothink/20260314_160023_n100/best_tutor_prompt_20260314_162535.txt"
    "frame_nothink|runs/tf-free-proposed/frame_nothink/20260314_061956_n100/best_tutor_prompt_20260314_064306.txt"
    "hintchain_nothink|runs/tf-free-proposed/hintchain_nothink/20260314_115156_n100/best_tutor_prompt_20260314_122233.txt"
    "hintgrad_nothink|runs/tf-free-proposed/hintgrad_nothink/20260315_055945_n100/best_tutor_prompt_20260315_064538.txt"
    "leakshield_nothink|runs/tf-free-proposed/leakshield_nothink/20260314_201314_n100/best_tutor_prompt_20260314_203941.txt"
    "metablend_nothink|runs/tf-free-proposed/metablend_nothink/20260315_004257_n100/best_tutor_prompt_20260315_011134.txt"
    "paretograd_nothink|runs/tf-free-proposed/paretograd_nothink/20260318_085332_n100/best_tutor_prompt_20260318_092754.txt"
    "popgrad_nothink|runs/tf-free-proposed/popgrad_nothink/20260313_174424_n100/best_tutor_prompt_20260313_183145.txt"
    "sokrat_nothink|runs/tf-free-proposed/sokrat_nothink/20260313_135148_n100/best_tutor_prompt_20260313_140748.txt"
)

INSIGHT_PROMPTS=(
    "contrastopt_nothink|runs/tf-free-insight/contrastopt_nothink/20260318_175543_n100/best_tutor_prompt_20260318_190153.txt"
    "decompreward_nothink|runs/tf-free-insight/decompreward_nothink/20260319_005629_n100/best_tutor_prompt_20260319_014643.txt"
    "promptdistill_nothink|runs/tf-free-insight/promptdistill_nothink/20260319_074202_n100/best_tutor_prompt_20260319_080821.txt"
    "thinkguard_nothink|runs/tf-free-insight/thinkguard_nothink/20260318_133511_n100/best_tutor_prompt_20260318_140218.txt"
)

NEXTGEN2_PROMPTS=(
    "anchorboost_nothink|runs/tf-free-nextgen2/anchorboost_nothink/20260319_141806_n100/best_tutor_prompt_20260319_151218.txt"
    "principlehint_nothink|runs/tf-free-nextgen2/principlehint_nothink/20260320_012142_n100/best_tutor_prompt_20260320_015448.txt"
)

# ── Run function ─────────────────────────────────────────────────────────────

run_eval() {
    local method="$1"
    local prompt_path="$2"
    local benchmark="$3"
    local category="$4"
    local max_items="$5"

    local out_dir="${OUTPUT_BASE}/${method}/${benchmark}_${category}"
    local results_file="${out_dir}/results.json"

    # Skip if already completed
    if [ -f "$results_file" ]; then
        echo "[SKIP] ${method} / ${benchmark}_${category} — already done"
        return 0
    fi

    echo "[RUN] ${method} / ${benchmark}_${category} (max_items=${max_items})"

    if [ "$DRY_RUN" = true ]; then
        echo "  python3 -m tr_free_pipeline.benchmark_eval \\"
        echo "    --prompt_path '$prompt_path' \\"
        echo "    --benchmark $benchmark --category $category \\"
        echo "    --output_dir '${OUTPUT_BASE}/${method}' \\"
        echo "    --tutor_model '$TUTOR_MODEL' --judge_model '$JUDGE_MODEL' \\"
        echo "    --max_items $max_items --max_workers $MAX_WORKERS"
        return 0
    fi

    python3 -m tr_free_pipeline.benchmark_eval \
        --prompt_path "$prompt_path" \
        --benchmark "$benchmark" \
        --category "$category" \
        --output_dir "${OUTPUT_BASE}/${method}" \
        --tutor_model "$TUTOR_MODEL" \
        --judge_model "$JUDGE_MODEL" \
        --max_items "$max_items" \
        --max_workers "$MAX_WORKERS" || {
        echo "[ERROR] Failed: ${method} / ${benchmark}_${category}"
        return 1
    }
}

run_all_benchmarks() {
    local method="$1"
    local prompt_path="$2"

    # OpenLearnLM
    run_eval "$method" "$prompt_path" openlearnlm skills "$SKILLS_MAX"
    run_eval "$method" "$prompt_path" openlearnlm content_knowledge "$CK_MAX"
    run_eval "$method" "$prompt_path" openlearnlm pedagogical_knowledge "$PK_MAX"
    run_eval "$method" "$prompt_path" openlearnlm attitude "$ATT_MAX"

    # MathTutorBench
    run_eval "$method" "$prompt_path" mathtutorbench scaffolding "$MTB_SCAFF_MAX"
    run_eval "$method" "$prompt_path" mathtutorbench pedagogy "$MTB_PED_MAX"
}

# ── Main execution ───────────────────────────────────────────────────────────

TOTAL_PROMPTS=27
echo "================================================================"
echo "OOD Benchmark Evaluation"
echo "================================================================"
echo "Total prompts: ${TOTAL_PROMPTS} (1 baseline + 7 published + 13 proposed + 4 insight + 2 nextgen2)"
echo "Benchmarks per prompt: 6"
echo "Total runs: $((TOTAL_PROMPTS * 6))"
echo "Output: ${OUTPUT_BASE}/"
echo "Test mode: ${TEST_MODE}"
echo "Dry run: ${DRY_RUN}"
echo "================================================================"
echo

# 1. Baseline
echo "=== Phase 1: Baseline ==="
IFS='|' read -r method prompt_path <<< "$BASELINE_PROMPT"
run_all_benchmarks "$method" "$prompt_path"
echo

# 2. Published methods
echo "=== Phase 2: Published Methods (${#PUBLISHED_PROMPTS[@]}) ==="
for entry in "${PUBLISHED_PROMPTS[@]}"; do
    IFS='|' read -r method prompt_path <<< "$entry"
    run_all_benchmarks "$method" "$prompt_path"
done
echo

# 3. Proposed methods
echo "=== Phase 3: Proposed Methods (${#PROPOSED_PROMPTS[@]}) ==="
for entry in "${PROPOSED_PROMPTS[@]}"; do
    IFS='|' read -r method prompt_path <<< "$entry"
    run_all_benchmarks "$method" "$prompt_path"
done
echo

# 4. Insight methods
echo "=== Phase 4: Insight Methods (${#INSIGHT_PROMPTS[@]}) ==="
for entry in "${INSIGHT_PROMPTS[@]}"; do
    IFS='|' read -r method prompt_path <<< "$entry"
    run_all_benchmarks "$method" "$prompt_path"
done
echo

# 5. NextGen2 methods
echo "=== Phase 5: NextGen2 Methods (${#NEXTGEN2_PROMPTS[@]}) ==="
for entry in "${NEXTGEN2_PROMPTS[@]}"; do
    IFS='|' read -r method prompt_path <<< "$entry"
    run_all_benchmarks "$method" "$prompt_path"
done
echo

echo "================================================================"
echo "All benchmark evaluations complete!"
echo "Run: python3 scripts/aggregate_benchmark_results.py"
echo "================================================================"
