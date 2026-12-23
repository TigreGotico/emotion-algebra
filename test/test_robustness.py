"""The robustness report must measure what it says it measures."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from emotion_algebra import provenance
from emotion_algebra.affect import AffectState

SCRIPT = Path(__file__).parents[1] / "scripts" / "robustness.py"
spec = importlib.util.spec_from_file_location("robustness", SCRIPT)
robustness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(robustness)

#: These are by construction because they read back constants that were chosen to
#: make them true, so a large enough change can still break them.
READ_BACK = {
    "rest is NOT the origin",
    "rest is mildly positive (the positivity offset)",
    "bad news lands harder than good (negativity bias)",
}


class TestClaimsReadThePerturbedConstants:
    def test_the_negativity_claim_reads_the_perturbed_bias(self, monkeypatch):
        monkeypatch.setattr("emotion_algebra.homeostasis.NEGATIVITY_BIAS", 0.5)
        assert not robustness.CLAIMS["bad news lands harder than good (negativity bias)"]()

    def test_the_origin_claim_reads_the_perturbed_set_point(self, monkeypatch):
        monkeypatch.setattr("emotion_algebra.homeostasis.SET_POINT", AffectState(positivity=0.9))
        assert robustness.CLAIMS["rest is NOT the origin"]()


class TestPerturbation:
    def test_every_guessed_constant_is_perturbed_or_named_as_unread(self):
        assert set(robustness.UNREAD) <= {c.key for c in provenance.guessed()}
        before = robustness._snapshot()
        try:
            robustness._perturb(lambda: 0.5)
            same = [n for m, n, value in before if getattr(m, n) == value]
        finally:
            robustness._restore(before)
        assert not same

    def test_fitted_prototype_axes_are_left_alone(self):
        fitted = ("positivity", "negativity", "arousal")
        before = robustness._snapshot()
        table = robustness.P.PROTOTYPES
        expected = {n: [getattr(s, a) for a in fitted] for n, s in table.items()}
        try:
            robustness._perturb(lambda: 0.5)
            assert {n: [getattr(s, a) for a in fitted] for n, s in table.items()} == expected
        finally:
            robustness._restore(before)

    def test_a_run_restores_every_constant(self):
        before = robustness._snapshot()
        robustness.survival(3, lambda: 0.5)
        assert robustness._snapshot() == before


class TestNoTautologyIsEarned:
    """A claim that no size of the constants can break is not EARNED."""

    @pytest.fixture(scope="class")
    def shares(self):
        rng = np.random.default_rng(0)
        near = robustness.survival(300, lambda: rng.uniform(0.5, 1.5))
        # Factors from 1/100 to 100: only signs and structure survive this.
        far = robustness.survival(300, lambda: 10.0 ** rng.uniform(-2.0, 2.0))
        return near, far

    def test_every_claim_holds_unperturbed(self):
        assert [n for n, claim in robustness.CLAIMS.items() if not claim()] == []

    def test_an_earned_claim_can_fail(self, shares):
        near, far = shares
        earned = [n for n in near if robustness.verdict(n, near[n], 300) == "EARNED"]
        assert earned
        assert [n for n in earned if far[n] == 1.0] == []

    def test_a_claim_by_construction_cannot_fail(self, shares):
        _, far = shares
        assert set(robustness.BY_CONSTRUCTION) <= set(robustness.CLAIMS)
        assert READ_BACK <= set(robustness.BY_CONSTRUCTION)
        structural = set(robustness.BY_CONSTRUCTION) - READ_BACK
        assert [n for n in structural if far[n] < 1.0] == []


class TestVerdict:
    @pytest.mark.parametrize("spread", [0.3, 0.5])
    def test_a_claim_by_construction_is_never_earned_or_fragile(self, spread):
        rng = np.random.default_rng(0)
        shares = robustness.survival(100, lambda: rng.uniform(1 - spread, 1 + spread))
        assert {robustness.verdict(n, shares[n], 100)
                for n in READ_BACK | set(robustness.BY_CONSTRUCTION)} == {"by construction"}

    @pytest.mark.parametrize("name, shares, expected", [
        # Five seeds of 1000 runs each, on both sides of the limit.
        ("fear -> avoidance", (0.504, 0.519, 0.501, 0.521, 0.482),
         "fragile or NOT EARNED (50% limit is within the sampling error)"),
        ("grief -> withdrawal", (0.898, 0.897, 0.886, 0.906, 0.901),
         "EARNED or fragile (90% limit is within the sampling error)"),
    ])
    def test_a_claim_on_a_limit_gets_one_verdict_for_every_seed(self, name, shares, expected):
        assert {robustness.verdict(name, s, 1000) for s in shares} == {expected}

    @pytest.mark.parametrize("share, expected", [
        (1.0, "EARNED"), (0.92, "EARNED"), (0.87, "fragile"), (0.54, "fragile"),
        (0.46, "NOT EARNED — an artefact of a chosen number"),
    ])
    def test_a_claim_away_from_a_limit_gets_a_plain_verdict(self, share, expected):
        assert robustness.verdict("fear -> avoidance", share, 1000) == expected

    def test_a_perfect_share_of_few_runs_is_not_earned(self):
        assert robustness.verdict("grief -> withdrawal", 1.0, 10) == (
            "EARNED or fragile (90% limit is within the sampling error)")

    def test_every_limit_inside_the_interval_is_named(self):
        assert robustness.verdict("grief -> withdrawal", 0.8, 10) == (
            "EARNED, fragile or NOT EARNED (90% and 50% limits are within the sampling error)")

    @pytest.mark.parametrize("share, runs, low, high", [
        # Wilson, z = 2, by hand: (share + 2/n -+ 2*sqrt(share*(1-share)/n + 1/n**2)) / (1 + 4/n)
        (1.0, 10, 1.0 / 1.4, 1.0),
        (0.0, 10, 0.0, 0.4 / 1.4),
        (0.5, 12, 0.25, 0.75),
    ])
    def test_the_interval_is_the_wilson_interval(self, share, runs, low, high):
        assert robustness.interval(share, runs) == pytest.approx((low, high))
