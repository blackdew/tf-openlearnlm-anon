"""
Training-free prompt optimization script.

Evolves the tutor system prompt using various optimization methods.
No model training required — only API calls.

Supported methods:
    - gepa:      GEPA (Genetic-Pareto reflective mutation)
    - ace:       ACE (Agentic Context Engineering)
    - opro:      OPRO (Optimization by PROmpting)
    - evoprompt: EvoPrompt (Evolutionary prompt optimization)
    - textgrad:  TextGrad (Textual gradient descent)
    - miprov2:   MIPROv2 (Bayesian instruction optimization)
    - tf_grpo:   Training-Free GRPO (Group Relative Policy Optimization)
    - sokrat:    SOKRAT (Structured Optimization of Knowledge through Retrieval-Augmented Tutoring)
    - popgrad:   PopGrad (Population Gradient Descent)
    - disco:     DisCO (Disclosure-Controlled Optimization)
    - frame:     FRAME (Framing-Aware Multi-pass Edit)
    - hintchain: HintChain (Progressive Hint Chain Optimization)
    - dualloop:  DualLoop (Behavioral Proxy-Guided Optimization)
    - leakshield: LeakShield (Two-Stage Leak-Priority Optimization)
    - metablend:  MetaBlend (Cross-Method Meta-Learning)
    - hintgrad:   HintGrad (Progressive Hint + TextGrad Hybrid)
    - curriculumopt: CurriculumOpt (Curriculum-Based Progressive Optimization)
    - condbridge: CondBridge (Dual-Condition Simultaneous Optimization)
    - adversarial: AdversarialScaffold (Adversarial Robustness Optimization)
    - paretograd: ParetoGrad (Multi-Objective Pareto Gradient Optimization)
    - thinkguard: ThinkGuard (CoT Direction Redirect Optimization)
    - contrastopt: ContrastOpt (Think/NoThink Contrastive Optimization)
    - decompreward: DecompReward (Decomposed Reward Micro-Gradient Optimization)
    - promptdistill: PromptDistill (NoThink Strategy Distillation)
    - anchorboost: AnchorBoost (Leak-Anchored Solve Optimization)
    - principlehint: PrincipleHint (Principle-Grounded Progressive Hint)

Usage:
    python -m tr_free_pipeline.run_optimization --config configs/gepa/base.yaml
    python -m tr_free_pipeline.run_optimization --config configs/gepa/base.yaml --method ace
    python -m tr_free_pipeline.run_optimization --config configs/gepa/base.yaml --method opro
    python -m tr_free_pipeline.run_optimization --config configs/gepa/base.yaml --max_metric_calls 20
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from tr_free_pipeline.checkpoint import find_latest_run, load_checkpoint
from tr_free_pipeline.config import load_config
from tr_free_pipeline.data_loader import load_dataset
from tr_free_pipeline.dialog_simulator import DialogSimulator
from tr_free_pipeline.evaluator import TutoringEvaluator


def _log_method_start(name: str, **params) -> None:
    """Print the per-method optimization-start banner."""
    print(f"Starting {name} optimization...")
    for k, v in params.items():
        print(f"  {k}={v}")
    print("-" * 60)


def _log_method_complete(name: str, result: dict) -> None:
    """Print the per-method optimization-complete banner."""
    print()
    print("=" * 60)
    print(f"{name} Optimization Complete!")
    print("=" * 60)
    print(f"Best score: {result['best_score']:.4f}")
    print(f"Best prompt length: {len(result['best_prompt'])} chars")


def run_gepa(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run GEPA optimization."""
    from tr_free_pipeline.adapter import TutoringGEPAAdapter

    adapter = TutoringGEPAAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    # Load reflection prompt template
    reflection_prompt_template = None
    if config.reflection.prompt_template_path:
        template_path = Path(config.reflection.prompt_template_path)
        if template_path.exists():
            with open(template_path) as f:
                reflection_prompt_template = f.read()
            print(f"Reflection template loaded from: {template_path}")

    _log_method_start("GEPA")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_metric_calls=config.optimization.max_metric_calls,
        reflection_minibatch_size=config.optimization.reflection_minibatch_size,
        candidate_selection=config.optimization.candidate_selection,
        frontier_type=config.optimization.frontier_type,
        skip_perfect_score=config.optimization.skip_perfect_score,
        reflection_prompt_template=reflection_prompt_template,
        seed=config.optimization.seed,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("GEPA", result)


def run_ace(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run ACE optimization."""
    from tr_free_pipeline.ace_adapter import TutoringACEAdapter

    adapter = TutoringACEAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        agent_model=config.tutor.model,
        reflection_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("ACE")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        epochs=config.optimization.ace_epochs,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("ACE", result)


def run_opro(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run OPRO optimization."""
    from tr_free_pipeline.opro_adapter import TutoringOPROAdapter

    adapter = TutoringOPROAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("OPRO")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("OPRO", result)


def run_evoprompt(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run EvoPrompt optimization."""
    from tr_free_pipeline.evoprompt_adapter import TutoringEvoPromptAdapter

    population_size = config.optimization.evoprompt_population_size
    eval_batch_size = 10
    max_generations = max(1, config.optimization.max_metric_calls // (population_size * eval_batch_size))

    adapter = TutoringEvoPromptAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
        population_size=population_size,
    )

    print("Starting EvoPrompt optimization...")
    print(f"  population_size={population_size}, max_generations={max_generations}")
    print("-" * 60)

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_generations=max_generations,
        eval_batch_size=eval_batch_size,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("EvoPrompt", result)


def run_textgrad(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run TextGrad optimization."""
    from tr_free_pipeline.textgrad_adapter import TutoringTextGradAdapter

    adapter = TutoringTextGradAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("TextGrad")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("TextGrad", result)


def run_miprov2(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run MIPROv2 optimization."""
    from tr_free_pipeline.miprov2_adapter import TutoringMIPROv2Adapter

    adapter = TutoringMIPROv2Adapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("MIPROv2")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("MIPROv2", result)


def run_sokrat(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run SOKRAT optimization."""
    from tr_free_pipeline.sokrat_adapter import TutoringSokratAdapter

    adapter = TutoringSokratAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("SOKRAT")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("SOKRAT", result)


def run_popgrad(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run PopGrad optimization."""
    from tr_free_pipeline.popgrad_adapter import TutoringPopGradAdapter

    population_size = 3
    eval_batch_size = 10
    max_iterations = max(1, config.optimization.max_metric_calls // (population_size * eval_batch_size))

    adapter = TutoringPopGradAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    print("Starting PopGrad optimization...")
    print(f"  population_size={population_size}, max_iterations={max_iterations}")
    print("-" * 60)

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=max_iterations,
        eval_batch_size=eval_batch_size,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("PopGrad", result)


def run_disco(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run DisCO optimization."""
    from tr_free_pipeline.disco_adapter import TutoringDiSCOAdapter

    adapter = TutoringDiSCOAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("DisCO")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("DisCO", result)


def run_frame(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run FRAME optimization."""
    from tr_free_pipeline.frame_adapter import TutoringFRAMEAdapter

    adapter = TutoringFRAMEAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("FRAME")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("FRAME", result)


def run_hintchain(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run HintChain optimization."""
    from tr_free_pipeline.hintchain_adapter import TutoringHintChainAdapter

    adapter = TutoringHintChainAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("HintChain")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("HintChain", result)


def run_dualloop(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run DualLoop optimization."""
    from tr_free_pipeline.dualloop_adapter import TutoringDualLoopAdapter

    adapter = TutoringDualLoopAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("DualLoop")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("DualLoop", result)


def run_tf_grpo(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run Training-Free GRPO optimization."""
    from tr_free_pipeline.tf_grpo_adapter import TutoringTFGRPOAdapter

    group_size = 4
    eval_batch_size = 10
    max_iterations = max(1, config.optimization.max_metric_calls // (group_size * eval_batch_size))

    adapter = TutoringTFGRPOAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
        group_size=group_size,
    )

    print("Starting Training-Free GRPO optimization...")
    print(f"  group_size={group_size}, max_iterations={max_iterations}")
    print("-" * 60)

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=max_iterations,
        eval_batch_size=eval_batch_size,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("Training-Free GRPO", result)


def run_leakshield(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run LeakShield optimization."""
    from tr_free_pipeline.leakshield_adapter import TutoringLeakShieldAdapter

    adapter = TutoringLeakShieldAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("LeakShield")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("LeakShield", result)


def run_metablend(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run MetaBlend optimization."""
    from tr_free_pipeline.metablend_adapter import TutoringMetaBlendAdapter

    adapter = TutoringMetaBlendAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("MetaBlend")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("MetaBlend", result)


def run_hintgrad(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run HintGrad optimization."""
    from tr_free_pipeline.hintgrad_adapter import TutoringHintGradAdapter

    adapter = TutoringHintGradAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("HintGrad")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("HintGrad", result)


def run_curriculumopt(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run CurriculumOpt optimization."""
    from tr_free_pipeline.curriculumopt_adapter import TutoringCurriculumOptAdapter

    adapter = TutoringCurriculumOptAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("CurriculumOpt")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("CurriculumOpt", result)


def run_condbridge(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run ConditionBridge optimization."""
    from tr_free_pipeline.condbridge_adapter import TutoringCondBridgeAdapter

    adapter = TutoringCondBridgeAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("ConditionBridge")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("ConditionBridge", result)


def run_adversarial(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run AdversarialScaffold optimization."""
    from tr_free_pipeline.adversarial_adapter import TutoringAdversarialAdapter

    adapter = TutoringAdversarialAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("AdversarialScaffold")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("AdversarialScaffold", result)


def run_paretograd(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run ParetoGrad optimization."""
    from tr_free_pipeline.paretograd_adapter import TutoringParetoGradAdapter

    population_size = 5
    eval_batch_size = 10
    max_iterations = max(1, config.optimization.max_metric_calls // (population_size * eval_batch_size))

    adapter = TutoringParetoGradAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
        population_size=population_size,
    )

    print("Starting ParetoGrad optimization...")
    print(f"  population_size={population_size}, max_iterations={max_iterations}")
    print("-" * 60)

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=max_iterations,
        eval_batch_size=eval_batch_size,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("ParetoGrad", result)


def run_thinkguard(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run ThinkGuard optimization."""
    from tr_free_pipeline.thinkguard_adapter import TutoringThinkGuardAdapter

    adapter = TutoringThinkGuardAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("ThinkGuard")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("ThinkGuard", result)


def run_contrastopt(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run ContrastOpt optimization."""
    from tr_free_pipeline.contrastopt_adapter import TutoringContrastOptAdapter

    adapter = TutoringContrastOptAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("ContrastOpt")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("ContrastOpt", result)


def run_decompreward(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run DecompReward optimization."""
    from tr_free_pipeline.decompreward_adapter import TutoringDecompRewardAdapter

    adapter = TutoringDecompRewardAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("DecompReward")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("DecompReward", result)


def run_promptdistill(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run PromptDistill optimization."""
    from tr_free_pipeline.promptdistill_adapter import TutoringPromptDistillAdapter

    adapter = TutoringPromptDistillAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("PromptDistill")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("PromptDistill", result)


def run_anchorboost(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run AnchorBoost optimization."""
    from tr_free_pipeline.anchorboost_adapter import TutoringAnchorBoostAdapter

    adapter = TutoringAnchorBoostAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("AnchorBoost")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("AnchorBoost", result)


def run_principlehint(config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint=None):
    """Run PrincipleHint optimization."""
    from tr_free_pipeline.principlehint_adapter import TutoringPrincipleHintAdapter

    adapter = TutoringPrincipleHintAdapter(
        dialog_simulator=dialog_simulator,
        evaluator=evaluator,
        optimizer_model=config.reflection.model,
        student_prompt_template=student_prompt,
        enable_thinking=config.enable_thinking,
        reward_thinking=config.reward_thinking,
    )

    _log_method_start("PrincipleHint")

    result = adapter.run_optimization(
        seed_prompt=seed_prompt,
        trainset=trainset,
        valset=valset,
        max_iterations=config.optimization.max_metric_calls // 10,
        run_dir=str(run_dir),
        checkpoint=checkpoint,
        patience=config.optimization.early_stop_patience,
    )

    _log_method_complete("PrincipleHint", result)


SUPPORTED_METHODS = [
    "gepa", "ace", "opro", "evoprompt", "textgrad", "miprov2", "tf_grpo", "sokrat",
    "popgrad", "disco", "frame", "hintchain", "dualloop",
    "leakshield", "metablend", "hintgrad", "curriculumopt", "condbridge", "adversarial", "paretograd",
    "thinkguard", "contrastopt", "decompreward", "promptdistill",
    "anchorboost", "principlehint",
]


def main():
    parser = argparse.ArgumentParser(
        description="Run training-free prompt optimization"
    )
    parser.add_argument(
        "--config", type=str, default="configs/gepa/base.yaml",
        help="Path to config YAML",
    )
    parser.add_argument(
        "--method", type=str, default=None, choices=SUPPORTED_METHODS,
        help="Optimization method (overrides config)",
    )
    parser.add_argument(
        "--max_metric_calls", type=int, default=None,
        help="Override max_metric_calls (for quick tests)",
    )
    parser.add_argument(
        "--max_train_problems", type=int, default=None,
        help="Override max training problems (for quick tests)",
    )
    parser.add_argument(
        "--max_eval_problems", type=int, default=None,
        help="Override max eval problems (for quick tests)",
    )
    parser.add_argument(
        "--run_dir", type=str, default=None,
        help="Override run directory",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from latest checkpoint in the most recent timestamp directory",
    )
    parser.add_argument(
        "--tutor_provider", type=str, default=None,
        choices=["vllm", "openrouter", "openai"],
        help="Override tutor LLM provider (vllm for local GPU)",
    )
    parser.add_argument(
        "--tutor_base_url", type=str, default=None,
        help="Override tutor base URL (e.g. http://localhost:8000/v1)",
    )
    parser.add_argument(
        "--tutor_model", type=str, default=None,
        help="Override tutor model name (HuggingFace ID for vLLM)",
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Apply CLI overrides
    if args.method is not None:
        config.optimization.method = args.method
    if args.max_metric_calls is not None:
        config.optimization.max_metric_calls = args.max_metric_calls
    if args.max_train_problems is not None:
        config.data.max_train_problems = args.max_train_problems
    if args.max_eval_problems is not None:
        config.data.max_eval_problems = args.max_eval_problems
    if args.run_dir is not None:
        config.run_dir = args.run_dir
    if args.tutor_provider is not None:
        config.tutor.provider = args.tutor_provider
    if args.tutor_base_url is not None:
        config.tutor.base_url = args.tutor_base_url
    if args.tutor_model is not None:
        config.tutor.model = args.tutor_model

    method = config.optimization.method

    print("=" * 60)
    print(f"Training-Free Prompt Optimization ({method.upper()})")
    print("=" * 60)
    print(f"Config: {args.config}")
    print(f"Method: {method}")
    print(f"Tutor model: {config.tutor.model}")
    print(f"Reflection model: {config.reflection.model}")
    print(f"Max metric calls: {config.optimization.max_metric_calls}")
    print(f"Thinking mode: {config.enable_thinking}")
    print(f"Reward thinking: {config.reward_thinking}")
    print(f"Run dir: {config.run_dir}")
    print()

    # Load seed prompt
    with open(config.seed_prompt_path) as f:
        seed_prompt = f.read()
    print(f"Seed prompt: {config.seed_prompt_path} ({len(seed_prompt)} chars)")

    # Load student prompt template
    student_prompt = ""
    if hasattr(config, "student_prompt_path") and config.student_prompt_path:
        student_prompt_path = Path(config.student_prompt_path)
        if student_prompt_path.exists():
            with open(student_prompt_path) as f:
                student_prompt = f.read()
            print(f"Student prompt: {config.student_prompt_path} ({len(student_prompt)} chars)")

    # Load datasets
    print("Loading training data...")
    # ACE can have its own smaller trainset size
    max_train = config.data.max_train_problems
    if method == "ace" and config.data.ace_max_train_problems is not None:
        max_train = config.data.ace_max_train_problems

    trainset = load_dataset(
        data_path=config.data.train_path,
        max_problems=max_train,
        seed=config.optimization.seed,
    )
    print(f"Training set: {len(trainset)} problems")

    valset = None
    if config.data.eval_path and Path(config.data.eval_path).exists():
        print("Loading evaluation data...")
        valset = load_dataset(
            data_path=config.data.eval_path,
            max_problems=config.data.max_eval_problems,
            seed=config.optimization.seed + 1,
        )
        print(f"Validation set: {len(valset)} problems")
    print()

    # Build shared pipeline components
    dialog_simulator = DialogSimulator(
        tutor_model=config.tutor.model,
        student_model=config.student.model,
        tutor_provider=config.tutor.provider,
        student_provider=config.student.provider,
        tutor_base_url=config.tutor.base_url,
        student_base_url=config.student.base_url,
        max_turns=config.dialog.max_turns,
        tutor_temperature=config.tutor.temperature,
        student_temperature=config.student.temperature,
        tutor_max_tokens=config.tutor.max_tokens,
        student_max_tokens=config.student.max_tokens,
        thinking_budget=config.dialog.thinking_budget,
    )

    evaluator = TutoringEvaluator(
        prompts_dir=config.reward.prompts_dir,
        lambda_penalty=config.reward.lambda_penalty,
        k_samples=config.reward.k_samples,
        judge_model=config.reward.judge_model,
        student_model=config.student.model,
        api_provider=config.reward.api_provider,
        student_provider=config.student.provider,
        student_base_url=config.student.base_url,
    )

    # Create run directory with timestamp subdirectory
    # Format: {run_dir}/{YYYYMMDD_HHMMSS}_n{train_size}/
    method_dir = Path(config.run_dir)
    n_train = len(trainset)
    run_tag = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_n{n_train}"
    checkpoint_data = None

    if args.resume:
        latest_run = find_latest_run(method_dir)
        if latest_run is not None:
            checkpoint_data = load_checkpoint(latest_run)
            if checkpoint_data is not None:
                run_dir = latest_run
                print(f"Resuming from: {run_dir}")
                print(f"  Checkpoint method: {checkpoint_data.get('_method', '?')}")
                print(f"  Checkpoint time: {checkpoint_data.get('_timestamp', '?')}")
            else:
                print(f"No checkpoint found in {latest_run}, starting fresh run")
                run_dir = method_dir / run_tag
        else:
            print(f"No previous runs found in {method_dir}, starting fresh run")
            run_dir = method_dir / run_tag
    else:
        run_dir = method_dir / run_tag

    run_dir.mkdir(parents=True, exist_ok=True)

    # Save config snapshot
    with open(run_dir / "config_snapshot.json", "w") as f:
        json.dump({
            "config_path": args.config,
            "method": method,
            "tutor_model": config.tutor.model,
            "student_model": config.student.model,
            "reflection_model": config.reflection.model,
            "max_metric_calls": config.optimization.max_metric_calls,
            "enable_thinking": config.enable_thinking,
            "reward_thinking": config.reward_thinking,
            "seed_prompt_path": config.seed_prompt_path,
            "student_prompt_path": getattr(config, "student_prompt_path", ""),
            "train_size": len(trainset),
            "val_size": len(valset) if valset else 0,
        }, f, indent=2)

    # Dispatch to method
    dispatch = {
        "gepa": run_gepa,
        "ace": run_ace,
        "opro": run_opro,
        "evoprompt": run_evoprompt,
        "textgrad": run_textgrad,
        "miprov2": run_miprov2,
        "tf_grpo": run_tf_grpo,
        "sokrat": run_sokrat,
        "popgrad": run_popgrad,
        "disco": run_disco,
        "frame": run_frame,
        "hintchain": run_hintchain,
        "dualloop": run_dualloop,
        "leakshield": run_leakshield,
        "metablend": run_metablend,
        "hintgrad": run_hintgrad,
        "curriculumopt": run_curriculumopt,
        "condbridge": run_condbridge,
        "adversarial": run_adversarial,
        "paretograd": run_paretograd,
        "thinkguard": run_thinkguard,
        "contrastopt": run_contrastopt,
        "decompreward": run_decompreward,
        "promptdistill": run_promptdistill,
        "anchorboost": run_anchorboost,
        "principlehint": run_principlehint,
    }
    if method not in dispatch:
        raise ValueError(f"Unknown method: {method}. Supported: {SUPPORTED_METHODS}")
    dispatch[method](config, trainset, valset, dialog_simulator, evaluator, seed_prompt, student_prompt, run_dir, checkpoint_data)

    print(f"\nAll results saved to: {run_dir}")


if __name__ == "__main__":
    main()

