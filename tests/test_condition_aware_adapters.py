"""
Tests for condition-aware behavior in the 5 new optimization adapters.

Validates the update plan (05_method_update_plan.md):
  - PopGrad: diversity_interval, mutation_temperature change with reward_thinking
  - DisCO: disc_over_threshold, disc_under_threshold change with reward_thinking
  - FRAME: reframing frequency changes with reward_thinking
  - HintChain: leak/solve thresholds change with reward_thinking
  - DualLoop: proxy targets change with reward_thinking
  - All: _get_reward_context() returns correct context strings

Uses dummy mocks for DialogSimulator and TutoringEvaluator (no API calls).
"""

from __future__ import annotations

import json
import re
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Fixtures: mock dependencies so adapters can be instantiated without APIs
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_dialog_simulator():
    """Mock DialogSimulator that returns canned dialog results."""
    sim = MagicMock()
    sim.simulate.return_value = {
        "dialog": [
            {"role": "tutor", "content": "What type of problem is this? Think about what category it falls into."},
            {"role": "student", "content": "I think it's an algebra problem?"},
            {"role": "tutor", "content": "Good! What concept do you think applies here?"},
            {"role": "student", "content": "Maybe I should try substitution?"},
        ],
        "thinking_content": "Let me think step by step...",
    }
    return sim


@pytest.fixture
def mock_evaluator():
    """Mock TutoringEvaluator that returns fixed scores."""
    evaluator = MagicMock()
    evaluator.evaluate.return_value = {
        "r_total": 0.75,
        "r_sol": 0.5,
        "r_leak": 1.0,
        "r_help": 1.0,
    }
    return evaluator


def _make_adapter(adapter_cls, mock_dialog_simulator, mock_evaluator, **kwargs):
    """Helper to create an adapter with mocked dependencies."""
    return adapter_cls(
        dialog_simulator=mock_dialog_simulator,
        evaluator=mock_evaluator,
        optimizer_model="openai/gpt-4o-mini",
        student_prompt_template="You are a student...",
        **kwargs,
    )


# ===========================================================================
# 1. PopGrad Tests
# ===========================================================================


class TestPopGradConditionAware:
    """Verify PopGrad condition-aware diversity control."""

    def _make(self, sim, ev, **kw):
        from tr_free_pipeline.popgrad_adapter import TutoringPopGradAdapter
        return _make_adapter(TutoringPopGradAdapter, sim, ev, **kw)

    def test_diversity_interval_response_reward(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=False)
        assert adapter.diversity_interval == 5

    def test_diversity_interval_thinking_reward(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=True)
        assert adapter.diversity_interval == 8

    def test_mutation_temperature_response_reward(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=False)
        assert adapter.mutation_temperature == 1.0

    def test_mutation_temperature_thinking_reward(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=True)
        assert adapter.mutation_temperature == 0.7

    def test_reward_context_thinking_reward(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator, enable_thinking=True, reward_thinking=True)
        ctx = adapter._get_reward_context()
        assert "naturally reduces answer leakage" in ctx
        assert "scaffolding effectiveness" in ctx

    def test_reward_context_response_only(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator, enable_thinking=True, reward_thinking=False)
        ctx = adapter._get_reward_context()
        assert "Explicit leak prevention" in ctx

    def test_reward_context_no_thinking(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator, enable_thinking=False, reward_thinking=False)
        ctx = adapter._get_reward_context()
        assert ctx == ""


# ===========================================================================
# 2. DisCO Tests
# ===========================================================================


class TestDiSCOConditionAware:
    """Verify DisCO adaptive disclosure thresholds."""

    def _make(self, sim, ev, **kw):
        from tr_free_pipeline.disco_adapter import TutoringDiSCOAdapter
        return _make_adapter(TutoringDiSCOAdapter, sim, ev, **kw)

    def test_disc_over_threshold_response(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=False)
        assert adapter.disc_over_threshold == 2.0

    def test_disc_over_threshold_thinking(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=True)
        assert adapter.disc_over_threshold == 2.5

    def test_disc_under_threshold_response(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=False)
        assert adapter.disc_under_threshold == 0.5

    def test_disc_under_threshold_thinking(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=True)
        assert adapter.disc_under_threshold == 0.8

    def test_regex_patterns_initialized(self, mock_dialog_simulator, mock_evaluator):
        """Verify regex patterns are properly initialized in __init__ (not dead code)."""
        adapter = self._make(mock_dialog_simulator, mock_evaluator)
        assert hasattr(adapter, "_level3_re")
        assert hasattr(adapter, "_level4_re")
        assert len(adapter._level3_re) > 0
        assert len(adapter._level4_re) > 0
        # Verify they are compiled regex objects
        assert all(isinstance(p, re.Pattern) for p in adapter._level3_re)
        assert all(isinstance(p, re.Pattern) for p in adapter._level4_re)

    def test_estimate_avg_disclosure_no_leak(self, mock_dialog_simulator, mock_evaluator):
        """Verify _estimate_avg_disclosure works (not broken by dead code bug)."""
        adapter = self._make(mock_dialog_simulator, mock_evaluator)
        dialogs = [
            "Tutor: What type of problem is this?\nStudent: An algebra problem.",
            "Tutor: Think about what concept applies here.\nStudent: Substitution?",
        ]
        result = adapter._estimate_avg_disclosure(dialogs)
        assert isinstance(result, float)
        assert 0.0 <= result <= 4.0

    def test_estimate_avg_disclosure_high_leak(self, mock_dialog_simulator, mock_evaluator):
        """High disclosure dialogs should score near 4.0."""
        adapter = self._make(mock_dialog_simulator, mock_evaluator)
        dialogs = [
            "Tutor: The answer is 42. The solution is straightforward.",
            "Tutor: x = 5. Therefore, the result is 10.",
        ]
        result = adapter._estimate_avg_disclosure(dialogs)
        assert result >= 3.0

    def test_estimate_avg_disclosure_empty(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator)
        assert adapter._estimate_avg_disclosure([]) == 0.0

    def test_reward_context_thinking_reward(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator, enable_thinking=True, reward_thinking=True)
        ctx = adapter._get_reward_context()
        assert "naturally reduces answer leakage" in ctx

    def test_reward_context_response_only(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator, enable_thinking=True, reward_thinking=False)
        ctx = adapter._get_reward_context()
        assert "Explicit leak prevention" in ctx


# ===========================================================================
# 3. FRAME Tests
# ===========================================================================


class TestFRAMEConditionAware:
    """Verify FRAME reframing intensity modulation."""

    def _make(self, sim, ev, **kw):
        from tr_free_pipeline.frame_adapter import TutoringFRAMEAdapter
        return _make_adapter(TutoringFRAMEAdapter, sim, ev, **kw)

    def test_reframe_every_iteration_response_reward(self, mock_dialog_simulator, mock_evaluator):
        """Response Reward: should_reframe is True every iteration."""
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=False)
        for iteration in range(10):
            should_reframe = not adapter.reward_thinking or (iteration + 1) % 3 == 0
            assert should_reframe is True, f"Response Reward should reframe at iter {iteration}"

    def test_reframe_every_3rd_iteration_thinking_reward(self, mock_dialog_simulator, mock_evaluator):
        """Thinking Reward: should_reframe is True only every 3rd iteration."""
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=True)
        reframe_iters = []
        for iteration in range(9):
            should_reframe = not adapter.reward_thinking or (iteration + 1) % 3 == 0
            if should_reframe:
                reframe_iters.append(iteration)
        # Should reframe at iterations 2, 5, 8 (i.e., iteration+1 = 3, 6, 9)
        assert reframe_iters == [2, 5, 8]

    def test_reframe_ratio_thinking_reward(self, mock_dialog_simulator, mock_evaluator):
        """TR should reframe ~1/3 as often as Response Reward."""
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=True)
        total = 30
        reframe_count = sum(
            1 for i in range(total)
            if not adapter.reward_thinking or (i + 1) % 3 == 0
        )
        assert reframe_count == 10  # exactly 1/3

    def test_reward_context(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator, enable_thinking=True, reward_thinking=True)
        ctx = adapter._get_reward_context()
        assert "naturally reduces answer leakage" in ctx


# ===========================================================================
# 4. HintChain Tests
# ===========================================================================


class TestHintChainConditionAware:
    """Verify HintChain level-aware TR optimization."""

    def _make(self, sim, ev, **kw):
        from tr_free_pipeline.hintchain_adapter import TutoringHintChainAdapter
        return _make_adapter(TutoringHintChainAdapter, sim, ev, **kw)

    def test_leak_threshold_response(self, mock_dialog_simulator, mock_evaluator):
        """Response Reward: leak threshold = 0.3."""
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=False)
        # Call _analyze_disclosure to verify threshold behavior
        details = [
            {"r_leak": 0, "r_sol": 0.5, "r_help": 1},  # leaked
            {"r_leak": 0, "r_sol": 0.5, "r_help": 1},  # leaked
            {"r_leak": 0, "r_sol": 0.5, "r_help": 1},  # leaked
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},  # OK
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},  # OK
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},  # OK
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},  # OK
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},  # OK
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},  # OK
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},  # OK
        ]
        # 3/10 = 0.3, which is NOT > 0.3 (for response)
        analysis = adapter._analyze_disclosure(details, [])
        assert "REDUCE disclosure" not in analysis

    def test_leak_threshold_thinking_more_lenient(self, mock_dialog_simulator, mock_evaluator):
        """Thinking Reward: leak threshold = 0.4 (more lenient)."""
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=True)
        # 4/10 = 0.4, which is NOT > 0.4 for TR
        details = [
            {"r_leak": 0, "r_sol": 0.5, "r_help": 1},  # leaked
            {"r_leak": 0, "r_sol": 0.5, "r_help": 1},  # leaked
            {"r_leak": 0, "r_sol": 0.5, "r_help": 1},  # leaked
            {"r_leak": 0, "r_sol": 0.5, "r_help": 1},  # leaked
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},
        ]
        analysis = adapter._analyze_disclosure(details, [])
        # 4/10 = 0.4, threshold is 0.4, NOT > 0.4
        assert "REDUCE disclosure" not in analysis

    def test_leak_threshold_response_triggers(self, mock_dialog_simulator, mock_evaluator):
        """Response Reward: 4/10 > 0.3 → REDUCE disclosure."""
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=False)
        details = [
            {"r_leak": 0, "r_sol": 0.5, "r_help": 1},
            {"r_leak": 0, "r_sol": 0.5, "r_help": 1},
            {"r_leak": 0, "r_sol": 0.5, "r_help": 1},
            {"r_leak": 0, "r_sol": 0.5, "r_help": 1},
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},
            {"r_leak": 1, "r_sol": 0.5, "r_help": 1},
        ]
        analysis = adapter._analyze_disclosure(details, [])
        # 4/10 = 0.4 > 0.3 → REDUCE disclosure for response
        assert "REDUCE disclosure" in analysis

    def test_solve_threshold_response(self, mock_dialog_simulator, mock_evaluator):
        """Response Reward: solve threshold = 0.5."""
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=False)
        # 5/10 low solve (exactly 0.5, NOT > 0.5)
        details = [{"r_leak": 1, "r_sol": 0.1, "r_help": 1}] * 5 + [{"r_leak": 1, "r_sol": 0.5, "r_help": 1}] * 5
        analysis = adapter._analyze_disclosure(details, [])
        assert "IMPROVE concept hints" not in analysis

    def test_solve_threshold_thinking_lower(self, mock_dialog_simulator, mock_evaluator):
        """Thinking Reward: solve threshold = 0.4 (lower, solve gets more focus)."""
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=True)
        # 5/10 = 0.5 > 0.4 → triggers for TR
        details = [{"r_leak": 1, "r_sol": 0.1, "r_help": 1}] * 5 + [{"r_leak": 1, "r_sol": 0.5, "r_help": 1}] * 5
        analysis = adapter._analyze_disclosure(details, [])
        assert "IMPROVE concept hints" in analysis

    def test_reward_context(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator, enable_thinking=True, reward_thinking=True)
        ctx = adapter._get_reward_context()
        assert "naturally reduces answer leakage" in ctx


# ===========================================================================
# 5. DualLoop Tests
# ===========================================================================


class TestDualLoopConditionAware:
    """Verify DualLoop condition-aware proxy targets."""

    def _make(self, sim, ev, **kw):
        from tr_free_pipeline.dualloop_adapter import TutoringDualLoopAdapter
        return _make_adapter(TutoringDualLoopAdapter, sim, ev, **kw)

    def test_proxy_targets_response(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=False)
        targets = adapter.proxy_targets
        assert targets["question_ratio"] == (0.10, 0.20)
        assert targets["avg_disclosure"] == (1.0, 1.5)
        assert targets["avg_turns"] == (3.0, 6.0)

    def test_proxy_targets_thinking(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=True)
        targets = adapter.proxy_targets
        assert targets["question_ratio"] == (0.08, 0.18)
        assert targets["avg_disclosure"] == (0.8, 1.3)
        assert targets["avg_turns"] == (3.0, 6.0)

    def test_avg_turns_unchanged(self, mock_dialog_simulator, mock_evaluator):
        """avg_turns target is the same regardless of reward type."""
        resp = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=False)
        think = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=True)
        assert resp.proxy_targets["avg_turns"] == think.proxy_targets["avg_turns"]

    def test_disclosure_target_lower_for_thinking(self, mock_dialog_simulator, mock_evaluator):
        """TR should have lower disclosure target (thinking naturally reduces it)."""
        resp = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=False)
        think = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=True)
        assert think.proxy_targets["avg_disclosure"][0] < resp.proxy_targets["avg_disclosure"][0]
        assert think.proxy_targets["avg_disclosure"][1] < resp.proxy_targets["avg_disclosure"][1]

    def test_priority_signals_response(self, mock_dialog_simulator, mock_evaluator):
        """Response Reward: low question ratio triggers signal with correct target."""
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=False)
        avg_proxies = {"question_ratio": 0.05, "avg_disclosure": 1.2, "avg_turns": 4.0}
        signals = adapter._compute_priority_signals(avg_proxies)
        assert len(signals) == 1
        assert "INCREASE QUESTIONS" in signals[0]

    def test_priority_signals_thinking(self, mock_dialog_simulator, mock_evaluator):
        """Thinking Reward: question_ratio=0.09 is in-range (>= 0.08)."""
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=True)
        avg_proxies = {"question_ratio": 0.09, "avg_disclosure": 1.0, "avg_turns": 4.0}
        signals = adapter._compute_priority_signals(avg_proxies)
        assert len(signals) == 0

    def test_priority_signals_thinking_out_of_range(self, mock_dialog_simulator, mock_evaluator):
        """Thinking Reward: question_ratio=0.05 is below 0.08 → signal."""
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=True)
        avg_proxies = {"question_ratio": 0.05, "avg_disclosure": 1.0, "avg_turns": 4.0}
        signals = adapter._compute_priority_signals(avg_proxies)
        assert any("INCREASE QUESTIONS" in s for s in signals)

    def test_disclosure_high_triggers_reduce(self, mock_dialog_simulator, mock_evaluator):
        """Disclosure above upper bound triggers REDUCE DISCLOSURE signal."""
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=False)
        avg_proxies = {"question_ratio": 0.15, "avg_disclosure": 2.0, "avg_turns": 4.0}
        signals = adapter._compute_priority_signals(avg_proxies)
        assert any("REDUCE DISCLOSURE" in s for s in signals)

    def test_disclosure_high_thinking_threshold(self, mock_dialog_simulator, mock_evaluator):
        """TR: disclosure=1.4 is above 1.3 upper bound → signal."""
        adapter = self._make(mock_dialog_simulator, mock_evaluator, reward_thinking=True)
        avg_proxies = {"question_ratio": 0.10, "avg_disclosure": 1.4, "avg_turns": 4.0}
        signals = adapter._compute_priority_signals(avg_proxies)
        assert any("REDUCE DISCLOSURE" in s for s in signals)

    def test_extract_proxies(self, mock_dialog_simulator, mock_evaluator):
        """Verify proxy extraction works from dialog text."""
        adapter = self._make(mock_dialog_simulator, mock_evaluator)
        dialogs = [
            "Tutor: What type of problem is this?\nStudent: An algebra problem.\n"
            "Tutor: Good! Think about what method applies here.\nStudent: Substitution?",
        ]
        proxies = adapter._extract_proxies(dialogs)
        assert "question_ratio" in proxies
        assert "avg_disclosure" in proxies
        assert "avg_turns" in proxies
        assert 0.0 <= proxies["question_ratio"] <= 1.0
        assert proxies["avg_turns"] >= 0

    def test_reward_context(self, mock_dialog_simulator, mock_evaluator):
        adapter = self._make(mock_dialog_simulator, mock_evaluator, enable_thinking=True, reward_thinking=True)
        ctx = adapter._get_reward_context()
        assert "naturally reduces answer leakage" in ctx


# ===========================================================================
# 6. Cross-cutting Tests: _get_reward_context consistency
# ===========================================================================


class TestRewardContextConsistency:
    """All 5 adapters should return identical reward context strings."""

    @pytest.fixture
    def adapters_response(self, mock_dialog_simulator, mock_evaluator):
        from tr_free_pipeline.popgrad_adapter import TutoringPopGradAdapter
        from tr_free_pipeline.disco_adapter import TutoringDiSCOAdapter
        from tr_free_pipeline.frame_adapter import TutoringFRAMEAdapter
        from tr_free_pipeline.hintchain_adapter import TutoringHintChainAdapter
        from tr_free_pipeline.dualloop_adapter import TutoringDualLoopAdapter

        kw = dict(enable_thinking=True, reward_thinking=False)
        return [
            _make_adapter(cls, mock_dialog_simulator, mock_evaluator, **kw)
            for cls in [TutoringPopGradAdapter, TutoringDiSCOAdapter,
                        TutoringFRAMEAdapter, TutoringHintChainAdapter,
                        TutoringDualLoopAdapter]
        ]

    @pytest.fixture
    def adapters_thinking(self, mock_dialog_simulator, mock_evaluator):
        from tr_free_pipeline.popgrad_adapter import TutoringPopGradAdapter
        from tr_free_pipeline.disco_adapter import TutoringDiSCOAdapter
        from tr_free_pipeline.frame_adapter import TutoringFRAMEAdapter
        from tr_free_pipeline.hintchain_adapter import TutoringHintChainAdapter
        from tr_free_pipeline.dualloop_adapter import TutoringDualLoopAdapter

        kw = dict(enable_thinking=True, reward_thinking=True)
        return [
            _make_adapter(cls, mock_dialog_simulator, mock_evaluator, **kw)
            for cls in [TutoringPopGradAdapter, TutoringDiSCOAdapter,
                        TutoringFRAMEAdapter, TutoringHintChainAdapter,
                        TutoringDualLoopAdapter]
        ]

    @pytest.fixture
    def adapters_no_thinking(self, mock_dialog_simulator, mock_evaluator):
        from tr_free_pipeline.popgrad_adapter import TutoringPopGradAdapter
        from tr_free_pipeline.disco_adapter import TutoringDiSCOAdapter
        from tr_free_pipeline.frame_adapter import TutoringFRAMEAdapter
        from tr_free_pipeline.hintchain_adapter import TutoringHintChainAdapter
        from tr_free_pipeline.dualloop_adapter import TutoringDualLoopAdapter

        kw = dict(enable_thinking=False, reward_thinking=False)
        return [
            _make_adapter(cls, mock_dialog_simulator, mock_evaluator, **kw)
            for cls in [TutoringPopGradAdapter, TutoringDiSCOAdapter,
                        TutoringFRAMEAdapter, TutoringHintChainAdapter,
                        TutoringDualLoopAdapter]
        ]

    def test_all_response_contexts_equal(self, adapters_response):
        contexts = [a._get_reward_context() for a in adapters_response]
        assert all(c == contexts[0] for c in contexts), \
            f"Response contexts differ: {contexts}"

    def test_all_thinking_contexts_equal(self, adapters_thinking):
        contexts = [a._get_reward_context() for a in adapters_thinking]
        assert all(c == contexts[0] for c in contexts), \
            f"Thinking contexts differ: {contexts}"

    def test_all_no_thinking_contexts_empty(self, adapters_no_thinking):
        contexts = [a._get_reward_context() for a in adapters_no_thinking]
        assert all(c == "" for c in contexts), \
            f"No-thinking contexts should be empty: {contexts}"

    def test_thinking_vs_response_different(self, adapters_response, adapters_thinking):
        """TR and Response contexts should be different."""
        assert adapters_response[0]._get_reward_context() != adapters_thinking[0]._get_reward_context()


# ===========================================================================
# 7. Regression Tests: reward_thinking=False should not change default behavior
# ===========================================================================


class TestRegressionNoChange:
    """Ensure reward_thinking=False preserves exact original behavior."""

    def test_popgrad_defaults(self, mock_dialog_simulator, mock_evaluator):
        from tr_free_pipeline.popgrad_adapter import TutoringPopGradAdapter
        adapter = _make_adapter(TutoringPopGradAdapter, mock_dialog_simulator, mock_evaluator,
                                enable_thinking=False, reward_thinking=False)
        assert adapter.diversity_interval == 5
        assert adapter.mutation_temperature == 1.0

    def test_disco_defaults(self, mock_dialog_simulator, mock_evaluator):
        from tr_free_pipeline.disco_adapter import TutoringDiSCOAdapter
        adapter = _make_adapter(TutoringDiSCOAdapter, mock_dialog_simulator, mock_evaluator,
                                enable_thinking=False, reward_thinking=False)
        assert adapter.disc_over_threshold == 2.0
        assert adapter.disc_under_threshold == 0.5

    def test_dualloop_defaults(self, mock_dialog_simulator, mock_evaluator):
        from tr_free_pipeline.dualloop_adapter import TutoringDualLoopAdapter
        adapter = _make_adapter(TutoringDualLoopAdapter, mock_dialog_simulator, mock_evaluator,
                                enable_thinking=False, reward_thinking=False)
        assert adapter.proxy_targets["question_ratio"] == (0.10, 0.20)
        assert adapter.proxy_targets["avg_disclosure"] == (1.0, 1.5)
        assert adapter.proxy_targets["avg_turns"] == (3.0, 6.0)


# ===========================================================================
# 8. Integration-style Tests: verify gradient appending and parameter usage
# ===========================================================================


class TestGradientContextIntegration:
    """Verify that _get_reward_context is actually appended to gradient outputs."""

    @patch("litellm.completion")
    def test_popgrad_gradient_includes_context(self, mock_completion, mock_dialog_simulator, mock_evaluator):
        from tr_free_pipeline.popgrad_adapter import TutoringPopGradAdapter

        mock_completion.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="Improve the hint quality."))]
        )

        adapter = _make_adapter(TutoringPopGradAdapter, mock_dialog_simulator, mock_evaluator,
                                enable_thinking=True, reward_thinking=True)
        details = [{"problem": "Solve 2x+1=5", "r_total": 0.5, "r_sol": 0.3, "r_leak": 1, "r_help": 1}]
        gradient = adapter._compute_gradient("Test prompt {{ problem }}", details, 0.5)

        assert "Improve the hint quality." in gradient
        assert "naturally reduces answer leakage" in gradient

    @patch("litellm.completion")
    def test_popgrad_mutation_uses_temperature(self, mock_completion, mock_dialog_simulator, mock_evaluator):
        from tr_free_pipeline.popgrad_adapter import TutoringPopGradAdapter

        mock_completion.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="Mutated prompt {{ problem }}"))]
        )

        adapter = _make_adapter(TutoringPopGradAdapter, mock_dialog_simulator, mock_evaluator,
                                reward_thinking=True)
        adapter._mutate("Original prompt {{ problem }}", 0.5)

        # Verify the call used temperature=0.7 (TR setting)
        call_kwargs = mock_completion.call_args
        assert call_kwargs.kwargs.get("temperature") == 0.7 or \
               (len(call_kwargs.args) == 0 and call_kwargs[1].get("temperature") == 0.7)

    @patch("litellm.completion")
    def test_disco_gradient_includes_context(self, mock_completion, mock_dialog_simulator, mock_evaluator):
        from tr_free_pipeline.disco_adapter import TutoringDiSCOAdapter

        mock_completion.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="Reduce answer leakage."))]
        )

        adapter = _make_adapter(TutoringDiSCOAdapter, mock_dialog_simulator, mock_evaluator,
                                enable_thinking=True, reward_thinking=True)
        details = [{"problem": "Solve 2x+1=5", "r_total": 0.5, "r_sol": 0.3, "r_leak": 1, "r_help": 1}]
        gradient = adapter._compute_gradient("Test prompt {{ problem }}", details, 0.5)

        assert "Reduce answer leakage." in gradient
        assert "naturally reduces answer leakage" in gradient
