#!/bin/bash
# =============================================================================
# OOD Benchmark Evaluation (Think variants): 105 prompts × 6 benchmarks = 630 eval runs
#
# Evaluates think best prompts + baseline on:
#   OpenLearnLM: skills(500), content_knowledge(193), pedagogical_knowledge(227), attitude(14)
#   MathTutorBench: scaffolding(200), pedagogy(200)
#
# Usage:
#   bash scripts/run_benchmark_eval_think.sh              # full run
#   bash scripts/run_benchmark_eval_think.sh --dry-run     # print commands only
#   bash scripts/run_benchmark_eval_think.sh --test        # 5 items per benchmark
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

OUTPUT_BASE="runs/benchmark_eval_think"
TUTOR_MODEL="openai/Qwen/Qwen3-8B"
TUTOR_API_BASE="http://localhost:8000/v1"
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
# 4 think variants per method: think_noreward, think_reward, pedagogical_think_noreward, pedagogical_think_reward

BASELINE_PROMPT="baseline_think|configs/prompts/tutor_prompt.txt"

PUBLISHED_PROMPTS=(
    "ace_think_noreward|runs/tf-free-published/ace_think_noreward/20260310_205941_n100/best_tutor_prompt_20260311_054100.txt"
    "ace_think_reward|runs/tf-free-published/ace_think_reward/20260311_055458_n100/best_tutor_prompt_20260311_143355.txt"
    "ace_pedagogical_think_noreward|runs/tf-free-published/ace_pedagogical_think_noreward/20260311_144736_n100/best_tutor_prompt_20260311_214858.txt"
    "ace_pedagogical_think_reward|runs/tf-free-published/ace_pedagogical_think_reward/20260311_220441_n100/best_tutor_prompt_20260312_072343.txt"
    "evoprompt_think_noreward|runs/tf-free-published/evoprompt_think_noreward/20260312_122804_n100/best_tutor_prompt_20260312_134417.txt"
    "evoprompt_think_reward|runs/tf-free-published/evoprompt_think_reward/20260312_135839_n100/best_tutor_prompt_20260312_152202.txt"
    "evoprompt_pedagogical_think_noreward|runs/tf-free-published/evoprompt_pedagogical_think_noreward/20260312_154146_n100/best_tutor_prompt_20260312_171108.txt"
    "evoprompt_pedagogical_think_reward|runs/tf-free-published/evoprompt_pedagogical_think_reward/20260312_172537_n100/best_tutor_prompt_20260312_184927.txt"
    "gepa_think_noreward|runs/tf-free-published/gepa_think_noreward/20260310_112224_n100/best_tutor_prompt_20260310_120441.txt"
    "gepa_think_reward|runs/tf-free-published/gepa_think_reward/20260310_121750_n100/best_tutor_prompt_20260310_130610.txt"
    "gepa_pedagogical_think_noreward|runs/tf-free-published/gepa_pedagogical_think_noreward/20260310_132022_n100/best_tutor_prompt_20260310_140811.txt"
    "gepa_pedagogical_think_reward|runs/tf-free-published/gepa_pedagogical_think_reward/20260310_142200_n100/best_tutor_prompt_20260310_151346.txt"
    "miprov2_think_noreward|runs/tf-free-published/miprov2_think_noreward/20260313_013232_n100/best_tutor_prompt_20260313_022905.txt"
    "miprov2_think_reward|runs/tf-free-published/miprov2_think_reward/20260313_024325_n100/best_tutor_prompt_20260313_032343.txt"
    "miprov2_pedagogical_think_noreward|runs/tf-free-published/miprov2_pedagogical_think_noreward/20260313_033624_n100/best_tutor_prompt_20260313_043647.txt"
    "miprov2_pedagogical_think_reward|runs/tf-free-published/miprov2_pedagogical_think_reward/20260313_045322_n100/best_tutor_prompt_20260313_063819.txt"
    "opro_think_noreward|runs/tf-free-published/opro_think_noreward/20260312_081021_n100/best_tutor_prompt_20260312_083348.txt"
    "opro_think_reward|runs/tf-free-published/opro_think_reward/20260312_084749_n100/best_tutor_prompt_20260312_091502.txt"
    "opro_pedagogical_think_noreward|runs/tf-free-published/opro_pedagogical_think_noreward/20260312_092841_n100/best_tutor_prompt_20260312_095353.txt"
    "opro_pedagogical_think_reward|runs/tf-free-published/opro_pedagogical_think_reward/20260312_100804_n100/best_tutor_prompt_20260312_105405.txt"
    "textgrad_think_noreward|runs/tf-free-published/textgrad_think_noreward/20260312_200931_n100/best_tutor_prompt_20260312_203857.txt"
    "textgrad_think_reward|runs/tf-free-published/textgrad_think_reward/20260312_205415_n100/best_tutor_prompt_20260312_212658.txt"
    "textgrad_pedagogical_think_noreward|runs/tf-free-published/textgrad_pedagogical_think_noreward/20260312_214309_n100/best_tutor_prompt_20260312_223717.txt"
    "textgrad_pedagogical_think_reward|runs/tf-free-published/textgrad_pedagogical_think_reward/20260312_225210_n100/best_tutor_prompt_20260313_000823.txt"
    "tf_grpo_think_noreward|runs/tf-free-published/tf_grpo_think_noreward/20260313_080312_n100/best_tutor_prompt_20260313_091431.txt"
    "tf_grpo_think_reward|runs/tf-free-published/tf_grpo_think_reward/20260313_092852_n100/best_tutor_prompt_20260313_104804.txt"
    "tf_grpo_pedagogical_think_noreward|runs/tf-free-published/tf_grpo_pedagogical_think_noreward/20260313_110345_n100/best_tutor_prompt_20260313_121216.txt"
    "tf_grpo_pedagogical_think_reward|runs/tf-free-published/tf_grpo_pedagogical_think_reward/20260313_122724_n100/best_tutor_prompt_20260313_133808.txt"
)

PROPOSED_PROMPTS=(
    "adversarial_think_noreward|runs/tf-free-proposed/adversarial_think_noreward/20260317_213616_n100/best_tutor_prompt_20260318_003520.txt"
    "adversarial_think_reward|runs/tf-free-proposed/adversarial_think_reward/20260318_005025_n100/best_tutor_prompt_20260318_025634.txt"
    "adversarial_pedagogical_think_noreward|runs/tf-free-proposed/adversarial_pedagogical_think_noreward/20260318_031049_n100/best_tutor_prompt_20260318_050310.txt"
    "adversarial_pedagogical_think_reward|runs/tf-free-proposed/adversarial_pedagogical_think_reward/20260318_051819_n100/best_tutor_prompt_20260318_083747.txt"
    "condbridge_think_noreward|runs/tf-free-proposed/condbridge_think_noreward/20260315_140145_n100/best_tutor_prompt_20260315_153950.txt"
    "condbridge_think_reward|runs/tf-free-proposed/condbridge_think_reward/20260315_155429_n100/best_tutor_prompt_20260317_163129.txt"
    "condbridge_pedagogical_think_noreward|runs/tf-free-proposed/condbridge_pedagogical_think_noreward/20260317_095003_n100/best_tutor_prompt_20260317_175745.txt"
    "condbridge_pedagogical_think_reward|runs/tf-free-proposed/condbridge_pedagogical_think_reward/20260317_181038_n100/best_tutor_prompt_20260317_190449.txt"
    "curriculumopt_think_noreward|runs/tf-free-proposed/curriculumopt_think_noreward/20260315_102151_n100/best_tutor_prompt_20260315_105206.txt"
    "curriculumopt_think_reward|runs/tf-free-proposed/curriculumopt_think_reward/20260315_110624_n100/best_tutor_prompt_20260315_113404.txt"
    "curriculumopt_pedagogical_think_noreward|runs/tf-free-proposed/curriculumopt_pedagogical_think_noreward/20260315_114818_n100/best_tutor_prompt_20260315_121140.txt"
    "curriculumopt_pedagogical_think_reward|runs/tf-free-proposed/curriculumopt_pedagogical_think_reward/20260315_122506_n100/best_tutor_prompt_20260315_125430.txt"
    "disco_think_noreward|runs/tf-free-proposed/disco_think_noreward/20260314_012544_n100/best_tutor_prompt_20260314_025642.txt"
    "disco_think_reward|runs/tf-free-proposed/disco_think_reward/20260314_031259_n100/best_tutor_prompt_20260314_034803.txt"
    "disco_pedagogical_think_noreward|runs/tf-free-proposed/disco_pedagogical_think_noreward/20260314_040141_n100/best_tutor_prompt_20260314_052034.txt"
    "disco_pedagogical_think_reward|runs/tf-free-proposed/disco_pedagogical_think_reward/20260314_053353_n100/best_tutor_prompt_20260314_060541.txt"
    "dualloop_think_noreward|runs/tf-free-proposed/dualloop_think_noreward/20260314_163915_n100/best_tutor_prompt_20260314_171306.txt"
    "dualloop_think_reward|runs/tf-free-proposed/dualloop_think_reward/20260314_172715_n100/best_tutor_prompt_20260314_182837.txt"
    "dualloop_pedagogical_think_noreward|runs/tf-free-proposed/dualloop_pedagogical_think_noreward/20260314_184142_n100/best_tutor_prompt_20260314_190742.txt"
    "dualloop_pedagogical_think_reward|runs/tf-free-proposed/dualloop_pedagogical_think_reward/20260314_192221_n100/best_tutor_prompt_20260314_195825.txt"
    "frame_think_noreward|runs/tf-free-proposed/frame_think_noreward/20260314_065525_n100/best_tutor_prompt_20260314_072944.txt"
    "frame_think_reward|runs/tf-free-proposed/frame_think_reward/20260314_074333_n100/best_tutor_prompt_20260314_085911.txt"
    "frame_pedagogical_think_noreward|runs/tf-free-proposed/frame_pedagogical_think_noreward/20260314_091356_n100/best_tutor_prompt_20260314_103027.txt"
    "frame_pedagogical_think_reward|runs/tf-free-proposed/frame_pedagogical_think_reward/20260314_104541_n100/best_tutor_prompt_20260314_113644.txt"
    "hintchain_think_noreward|runs/tf-free-proposed/hintchain_think_noreward/20260314_123252_n100/best_tutor_prompt_20260314_131240.txt"
    "hintchain_think_reward|runs/tf-free-proposed/hintchain_think_reward/20260314_132515_n100/best_tutor_prompt_20260314_134811.txt"
    "hintchain_pedagogical_think_noreward|runs/tf-free-proposed/hintchain_pedagogical_think_noreward/20260314_140303_n100/best_tutor_prompt_20260314_144932.txt"
    "hintchain_pedagogical_think_reward|runs/tf-free-proposed/hintchain_pedagogical_think_reward/20260314_150346_n100/best_tutor_prompt_20260314_154723.txt"
    "hintgrad_think_noreward|runs/tf-free-proposed/hintgrad_think_noreward/20260315_065945_n100/best_tutor_prompt_20260315_073057.txt"
    "hintgrad_think_reward|runs/tf-free-proposed/hintgrad_think_reward/20260315_074416_n100/best_tutor_prompt_20260315_080536.txt"
    "hintgrad_pedagogical_think_noreward|runs/tf-free-proposed/hintgrad_pedagogical_think_noreward/20260315_081952_n100/best_tutor_prompt_20260315_085421.txt"
    "hintgrad_pedagogical_think_reward|runs/tf-free-proposed/hintgrad_pedagogical_think_reward/20260315_090854_n100/best_tutor_prompt_20260315_093540.txt"
    "leakshield_think_noreward|runs/tf-free-proposed/leakshield_think_noreward/20260314_205125_n100/best_tutor_prompt_20260314_213011.txt"
    "leakshield_think_reward|runs/tf-free-proposed/leakshield_think_reward/20260314_214527_n100/best_tutor_prompt_20260314_221407.txt"
    "leakshield_pedagogical_think_noreward|runs/tf-free-proposed/leakshield_pedagogical_think_noreward/20260314_222803_n100/best_tutor_prompt_20260314_225225.txt"
    "leakshield_pedagogical_think_reward|runs/tf-free-proposed/leakshield_pedagogical_think_reward/20260314_230701_n100/best_tutor_prompt_20260315_002754.txt"
    "metablend_think_noreward|runs/tf-free-proposed/metablend_think_noreward/20260315_012321_n100/best_tutor_prompt_20260315_022443.txt"
    "metablend_think_reward|runs/tf-free-proposed/metablend_think_reward/20260315_023955_n100/best_tutor_prompt_20260315_035903.txt"
    "metablend_pedagogical_think_noreward|runs/tf-free-proposed/metablend_pedagogical_think_noreward/20260315_041442_n100/best_tutor_prompt_20260315_045409.txt"
    "metablend_pedagogical_think_reward|runs/tf-free-proposed/metablend_pedagogical_think_reward/20260315_050836_n100/best_tutor_prompt_20260315_054155.txt"
    "paretograd_think_noreward|runs/tf-free-proposed/paretograd_think_noreward/20260319_125716_n100/best_tutor_prompt_20260319_135946.txt"
    "paretograd_think_reward|runs/tf-free-proposed/paretograd_think_reward/20260318_095159_n100/best_tutor_prompt_20260318_105139.txt"
    "paretograd_pedagogical_think_noreward|runs/tf-free-proposed/paretograd_pedagogical_think_noreward/20260318_110426_n100/best_tutor_prompt_20260318_120657.txt"
    "paretograd_pedagogical_think_reward|runs/tf-free-proposed/paretograd_pedagogical_think_reward/20260318_122124_n100/best_tutor_prompt_20260318_131933.txt"
    "popgrad_think_noreward|runs/tf-free-proposed/popgrad_think_noreward/20260313_184545_n100/best_tutor_prompt_20260313_194900.txt"
    "popgrad_think_reward|runs/tf-free-proposed/popgrad_think_reward/20260313_200117_n100/best_tutor_prompt_20260313_211822.txt"
    "popgrad_pedagogical_think_noreward|runs/tf-free-proposed/popgrad_pedagogical_think_noreward/20260313_213251_n100/best_tutor_prompt_20260313_224139.txt"
    "popgrad_pedagogical_think_reward|runs/tf-free-proposed/popgrad_pedagogical_think_reward/20260313_225533_n100/best_tutor_prompt_20260314_001526.txt"
    "sokrat_think_noreward|runs/tf-free-proposed/sokrat_think_noreward/20260313_142145_n100/best_tutor_prompt_20260313_150554.txt"
    "sokrat_think_reward|runs/tf-free-proposed/sokrat_think_reward/20260313_151855_n100/best_tutor_prompt_20260313_153905.txt"
    "sokrat_pedagogical_think_noreward|runs/tf-free-proposed/sokrat_pedagogical_think_noreward/20260313_155357_n100/best_tutor_prompt_20260313_164120.txt"
    "sokrat_pedagogical_think_reward|runs/tf-free-proposed/sokrat_pedagogical_think_reward/20260313_165601_n100/best_tutor_prompt_20260313_172956.txt"
)

INSIGHT_PROMPTS=(
    "contrastopt_think_noreward|runs/tf-free-insight/contrastopt_think_noreward/20260318_191521_n100/best_tutor_prompt_20260318_202127.txt"
    "contrastopt_think_reward|runs/tf-free-insight/contrastopt_think_reward/20260318_203624_n100/best_tutor_prompt_20260318_212519.txt"
    "contrastopt_pedagogical_think_noreward|runs/tf-free-insight/contrastopt_pedagogical_think_noreward/20260318_214017_n100/best_tutor_prompt_20260318_225359.txt"
    "contrastopt_pedagogical_think_reward|runs/tf-free-insight/contrastopt_pedagogical_think_reward/20260318_230714_n100/best_tutor_prompt_20260319_004131.txt"
    "decompreward_think_noreward|runs/tf-free-insight/decompreward_think_noreward/20260319_015952_n100/best_tutor_prompt_20260319_030722.txt"
    "decompreward_think_reward|runs/tf-free-insight/decompreward_think_reward/20260319_032232_n100/best_tutor_prompt_20260319_044322.txt"
    "decompreward_pedagogical_think_noreward|runs/tf-free-insight/decompreward_pedagogical_think_noreward/20260319_045711_n100/best_tutor_prompt_20260319_055536.txt"
    "decompreward_pedagogical_think_reward|runs/tf-free-insight/decompreward_pedagogical_think_reward/20260319_060959_n100/best_tutor_prompt_20260319_072533.txt"
    "promptdistill_think_noreward|runs/tf-free-insight/promptdistill_think_noreward/20260319_082014_n100/best_tutor_prompt_20260319_085839.txt"
    "promptdistill_think_reward|runs/tf-free-insight/promptdistill_think_reward/20260319_091104_n100/best_tutor_prompt_20260319_101516.txt"
    "promptdistill_pedagogical_think_noreward|runs/tf-free-insight/promptdistill_pedagogical_think_noreward/20260319_102942_n100/best_tutor_prompt_20260319_114902.txt"
    "promptdistill_pedagogical_think_reward|runs/tf-free-insight/promptdistill_pedagogical_think_reward/20260319_120332_n100/best_tutor_prompt_20260319_124132.txt"
    "thinkguard_think_noreward|runs/tf-free-insight/thinkguard_think_noreward/20260318_141514_n100/best_tutor_prompt_20260318_144124.txt"
    "thinkguard_think_reward|runs/tf-free-insight/thinkguard_think_reward/20260318_145524_n100/best_tutor_prompt_20260318_152437.txt"
    "thinkguard_pedagogical_think_noreward|runs/tf-free-insight/thinkguard_pedagogical_think_noreward/20260318_154015_n100/best_tutor_prompt_20260318_161742.txt"
    "thinkguard_pedagogical_think_reward|runs/tf-free-insight/thinkguard_pedagogical_think_reward/20260318_163216_n100/best_tutor_prompt_20260318_174229.txt"
)

NEXTGEN2_PROMPTS=(
    "anchorboost_think_noreward|runs/tf-free-nextgen2/anchorboost_think_noreward/20260319_152811_n100/best_tutor_prompt_20260319_205410.txt"
    "anchorboost_think_reward|runs/tf-free-nextgen2/anchorboost_think_reward/20260319_211053_n100/best_tutor_prompt_20260319_225123.txt"
    "anchorboost_pedagogical_think_noreward|runs/tf-free-nextgen2/anchorboost_pedagogical_think_noreward/20260319_230634_n100/best_tutor_prompt_20260319_233556.txt"
    "anchorboost_pedagogical_think_reward|runs/tf-free-nextgen2/anchorboost_pedagogical_think_reward/20260319_235027_n100/best_tutor_prompt_20260320_010440.txt"
    "principlehint_think_noreward|runs/tf-free-nextgen2/principlehint_think_noreward/20260320_021031_n100/best_tutor_prompt_20260320_024740.txt"
    "principlehint_think_reward|runs/tf-free-nextgen2/principlehint_think_reward/20260320_030257_n100/best_tutor_prompt_20260320_033421.txt"
    "principlehint_pedagogical_think_noreward|runs/tf-free-nextgen2/principlehint_pedagogical_think_noreward/20260320_035043_n100/best_tutor_prompt_20260320_044357.txt"
    "principlehint_pedagogical_think_reward|runs/tf-free-nextgen2/principlehint_pedagogical_think_reward/20260320_045935_n100/best_tutor_prompt_20260320_053855.txt"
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
        echo "    --tutor_model '$TUTOR_MODEL' --tutor_api_base '$TUTOR_API_BASE' \\"
        echo "    --judge_model '$JUDGE_MODEL' \\"
        echo "    --max_items $max_items --max_workers $MAX_WORKERS"
        return 0
    fi

    python3 -m tr_free_pipeline.benchmark_eval \
        --prompt_path "$prompt_path" \
        --benchmark "$benchmark" \
        --category "$category" \
        --output_dir "${OUTPUT_BASE}/${method}" \
        --tutor_model "$TUTOR_MODEL" \
        --tutor_api_base "$TUTOR_API_BASE" \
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

TOTAL_PROMPTS=105
echo "================================================================"
echo "OOD Benchmark Evaluation (Think variants)"
echo "================================================================"
echo "Total prompts: ${TOTAL_PROMPTS} (1 baseline + 28 published + 52 proposed + 16 insight + 8 nextgen2)"
echo "Benchmarks per prompt: 6"
echo "Total runs: $((TOTAL_PROMPTS * 6))"
echo "Tutor model: ${TUTOR_MODEL}"
echo "Output: ${OUTPUT_BASE}/"
echo "Test mode: ${TEST_MODE}"
echo "Dry run: ${DRY_RUN}"
echo "================================================================"
echo

# 1. Baseline (with think model)
echo "=== Phase 1: Baseline (think) ==="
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
echo "All think benchmark evaluations complete!"
echo "================================================================"
