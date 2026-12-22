"""The robustness report must measure what it says it measures."""
import importlib.util
from pathlib import Path

import pytest

from emotion_algebra.affect import AffectState

SCRIPT = Path(__file__).parents[1] / "scripts" / "robustness.py"
spec = importlib.util.spec_from_file_location("robustness", SCRIPT)
robustness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(robustness)


class TestClaimsReadThePerturbedConstants:
    @pytest.mark.xfail(strict=True, reason="emotion-algebra#45")
    def test_the_negativity_claim_reads_the_perturbed_bias(self, monkeypatch):
        monkeypatch.setattr("emotion_algebra.homeostasis.NEGATIVITY_BIAS", 0.5)
        assert not robustness.CLAIMS["bad news lands harder than good (negativity bias)"]()

    @pytest.mark.xfail(strict=True, reason="emotion-algebra#45")
    def test_the_origin_claim_reads_the_perturbed_set_point(self, monkeypatch):
        monkeypatch.setattr("emotion_algebra.homeostasis.SET_POINT", AffectState(positivity=0.9))
        assert robustness.CLAIMS["rest is NOT the origin"]()
