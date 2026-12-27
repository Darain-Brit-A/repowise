"""Pricing-table lookups for the cost tracker.

Regression guard for the nano tier: an unlisted model silently falls back to
the Sonnet-tier default rate, which overstates a cheap indexing run by ~40x.
"""

from __future__ import annotations

import re

import pytest

from repowise.core.cost_estimator.pricing import _COST_TABLE_EXACT, lookup_cost
from repowise.core.generation.cost_tracker import (
    _FALLBACK_PRICING,
    _PRICING,
    _family_pricing,
    get_model_pricing,
    resolve_model_pricing,
)
from repowise.core.providers.llm.specs import PROVIDER_SPECS, dashed_claude_id


def test_nano_models_priced_at_nano_rate_not_fallback() -> None:
    # Each generation is priced from its own published rate; what matters is
    # that neither lands on the Sonnet-tier fallback.
    for model, expected in (
        ("gpt-5-nano", {"input": 0.05, "output": 0.40}),
        ("gpt-5.4-nano", {"input": 0.20, "output": 1.25}),
    ):
        pricing = get_model_pricing(model)
        assert pricing == expected
        assert pricing != _FALLBACK_PRICING


def test_luna_priced_from_its_own_row_not_the_gpt5_flagship_tier() -> None:
    """This model's failure mode is over-pricing, not the fallback.

    ``gpt-5.6-luna`` carries no "nano"/"mini" qualifier, so with no exact row
    ``_family_pricing``'s gpt-5 branch prices it at the flagship $2.50/$15,
    12.5x over on output, and nowhere near ``_FALLBACK_PRICING``, so the usual
    "not the fallback" assertion would pass while the number was wrong. Assert
    the exact published rate instead.
    """
    assert get_model_pricing("gpt-5.6-luna") == {"input": 0.20, "output": 1.20}


@pytest.mark.parametrize(
    "model",
    [
        model
        for name in ("openai", "anthropic", "gemini", "deepseek", "openrouter")
        for model in PROVIDER_SPECS[name].models
    ],
)
def test_every_listed_paid_model_has_a_rate_in_both_tables(model: str) -> None:
    """A picker model missing from a table estimates as free and records the fallback."""
    rates = lookup_cost(model)
    assert rates is not None and rates != (0.0, 0.0)
    assert resolve_model_pricing(model) is not None


def test_unknown_model_still_falls_back() -> None:
    assert get_model_pricing("totally-made-up-model-9000") == _FALLBACK_PRICING


def test_subscription_cli_models_are_zero_cost() -> None:
    """A Claude subscription is not metered API spend in the runtime ledger."""
    for model in (
        "codex_cli/gpt-5.5",
        "claude_cli/claude-haiku-4-5",
        "opencode/anthropic/claude-sonnet-4-6",
    ):
        assert get_model_pricing(model) == {"input": 0.0, "output": 0.0}


def test_dated_opus_variant_prices_at_opus_tier_not_sonnet_fallback() -> None:
    # An Opus session id the exact table misses (dated / future point release)
    # must resolve to the Opus tier, not the Sonnet-priced fallback — otherwise
    # an Opus user's savings are undercounted ~5x.
    for model in ("claude-opus-4-8-20260514", "claude-opus-4-9", "claude-opus-5"):
        pricing = get_model_pricing(model)
        assert pricing == {"input": 5.0, "output": 25.0}
        assert pricing != _FALLBACK_PRICING


def test_family_prefix_covers_sonnet_and_haiku_variants() -> None:
    # Sonnet's tier is byte-identical to _FALLBACK_PRICING, so assert the family
    # matcher actually resolved it rather than the value alone.
    assert _family_pricing("claude-sonnet-4-9") == {"input": 3.0, "output": 15.0}
    assert _family_pricing("totally-made-up-model-9000") is None
    assert get_model_pricing("claude-haiku-5") == {"input": 1.0, "output": 5.0}


def test_haiku_5_5_is_priced_below_the_haiku_family_rate() -> None:
    assert get_model_pricing("claude-haiku-5-5") == {"input": 0.1, "output": 0.5}


_CLAUDE_POINT_RELEASES = [
    model for model in _COST_TABLE_EXACT if re.fullmatch(r"claude-[a-z]+-\d+-\d+", model)
]


@pytest.mark.parametrize("vendor", ["", "anthropic/", "openrouter/anthropic/"])
@pytest.mark.parametrize("dashed", _CLAUDE_POINT_RELEASES)
def test_dotted_claude_id_prices_as_its_dashed_row(dashed: str, vendor: str) -> None:
    """Routers write ``claude-haiku-5.5`` where both tables write ``claude-haiku-5-5``."""
    dotted = vendor + re.sub(r"-(\d+)$", r".\1", dashed)
    assert dotted != vendor + dashed
    assert resolve_model_pricing(dotted) == _PRICING[dashed]
    assert lookup_cost(dotted) == _COST_TABLE_EXACT[dashed]
    # A dated id has no exact row, so this pins the family fallback too.
    dated = "-20261201"
    assert resolve_model_pricing(dotted + dated) == resolve_model_pricing(dashed + dated)
    assert lookup_cost(dotted + dated) == lookup_cost(dashed + dated)


def test_routed_dotted_haiku_5_5_is_not_priced_at_the_haiku_family_rate() -> None:
    assert resolve_model_pricing("anthropic/claude-haiku-5.5") == {"input": 0.1, "output": 0.5}
    assert lookup_cost("anthropic/claude-haiku-5.5") == (0.0001, 0.0005)


@pytest.mark.parametrize(
    "model", ["claude-fable-5", "claude-fable-5-1", "claude-fable-5.1", "claude-fable-5-1-20260901"]
)
def test_fable_5_and_5_1_are_priced_above_fable_5_2(model: str) -> None:
    assert resolve_model_pricing(model) == {"input": 10.0, "output": 50.0}
    assert lookup_cost(model) == (0.01, 0.05)
    assert resolve_model_pricing("claude-fable-5-2-20261201") == {"input": 8.0, "output": 40.0}


@pytest.mark.parametrize(
    "model",
    [
        "gpt-6.1-sol",
        "openai/gpt-6.1-sol",
        "gemini-3.5-flash-lite",
        "kimi-k2.6",
        "claude_cli/claude-haiku-5.5",
        "anthropic.claude-haiku-5-5",
    ],
)
def test_a_dot_outside_a_claude_id_is_kept(model: str) -> None:
    assert dashed_claude_id(model) == model


def test_a_dotted_gpt_id_keeps_its_own_row() -> None:
    assert resolve_model_pricing("openai/gpt-6.1-sol") == _PRICING["gpt-6.1-sol"]
    assert lookup_cost("openai/gpt-6.1-sol") == _COST_TABLE_EXACT["gpt-6.1-sol"]


def test_gpt5_variants_resolve_by_tier_qualifier() -> None:
    assert get_model_pricing("gpt-5.5-nano") == {"input": 0.20, "output": 1.25}
    assert get_model_pricing("gpt-5.5-mini") == {"input": 0.75, "output": 4.50}
    # A plain future gpt-5 variant gets the base GPT-5 tier, not the fallback.
    assert get_model_pricing("gpt-5.5") == {"input": 2.50, "output": 15.0}
