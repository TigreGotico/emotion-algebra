"""Temperament drives relax() and perturb(); expected values are hand-computed."""
import math
import re
from pathlib import Path

import pytest

from emotion_algebra import AffectState, Temperament, perturb, relax
from emotion_algebra.homeostasis import SET_POINT

DOCS = Path(__file__).parent.parent / "docs" / "agents.md"


def decay(dt, half_life):
    return math.exp(-math.log(2) * dt / half_life)


def test_set_point_is_the_attractor():
    target = AffectState(positivity=0.5, potency=0.2)
    t = Temperament(set_point=target)
    start = AffectState(positivity=0.9, potency=-0.6)
    out = relax(start, dt=300.0, temperament=t)  # one half-life: gap halves
    assert out.positivity == pytest.approx(0.5 + (0.9 - 0.5) * 0.5)
    assert out.potency == pytest.approx(0.2 + (-0.6 - 0.2) * 0.5)


def test_resilience_is_the_half_life():
    start = AffectState(negativity=0.8)
    t = Temperament(resilience=900.0)
    out = relax(start, dt=450.0, temperament=t)
    gap = 0.8 - SET_POINT.negativity
    assert out.negativity == pytest.approx(
        SET_POINT.negativity + gap * decay(450.0, 900.0)
    )


def test_negativity_bias_scales_negative_pushes_only():
    t = Temperament(negativity_bias=2.0)
    out = perturb(SET_POINT, {"negativity": 0.1, "positivity": 0.1}, temperament=t)
    assert out.negativity == pytest.approx(SET_POINT.negativity + 0.1 * 2.0)
    assert out.positivity == pytest.approx(SET_POINT.positivity + 0.1)


def test_explicit_floats_override_temperament():
    t = Temperament(resilience=900.0, negativity_bias=2.0)
    start = AffectState(negativity=0.8)
    out = relax(start, dt=300.0, half_life=300.0, temperament=t)
    assert out.negativity == pytest.approx(
        SET_POINT.negativity + (0.8 - SET_POINT.negativity) * 0.5
    )
    other = AffectState(positivity=0.9)
    out = relax(start, dt=300.0, toward=other, temperament=t)
    assert out.positivity == pytest.approx(0.9 + (0.0 - 0.9) * decay(300.0, 900.0))
    out = perturb(SET_POINT, {"negativity": 0.1}, negativity_bias=3.0, temperament=t)
    assert out.negativity == pytest.approx(SET_POINT.negativity + 0.3)


def test_old_calls_unchanged():
    start = AffectState(positivity=0.9, negativity=0.4)
    out = relax(start, dt=300.0)
    assert out.positivity == pytest.approx(
        SET_POINT.positivity + (0.9 - SET_POINT.positivity) * 0.5
    )
    assert out.negativity == pytest.approx(
        SET_POINT.negativity + (0.4 - SET_POINT.negativity) * 0.5
    )
    out = relax(start, dt=100.0, half_life=100.0)
    assert out.positivity == pytest.approx(
        SET_POINT.positivity + (0.9 - SET_POINT.positivity) * 0.5
    )
    out = perturb(SET_POINT, {"negativity": 0.2})
    assert out.negativity == pytest.approx(SET_POINT.negativity + 0.3)
    out = perturb(SET_POINT, {"negativity": 0.2}, 2.0)
    assert out.negativity == pytest.approx(SET_POINT.negativity + 0.4)


def test_docs_agents_example_bad_news_lands_harder_on_anxious_agent():
    text = DOCS.read_text()
    section = text.split("## Temperament: why two agents differ")[1].split("\n## ")[0]
    blocks = re.findall(r"```python\n(.*?)```", section, re.S)
    ns = {}
    for block in blocks:
        exec(block, ns)
    cheerful, anxious = ns["cheerful"], ns["anxious"]
    cheer_gap = ns["cheerful_hit"].negativity - cheerful.set_point.negativity
    anx_gap = ns["anxious_hit"].negativity - anxious.set_point.negativity
    assert cheer_gap == pytest.approx(0.2 * 1.5)
    assert anx_gap == pytest.approx(0.2 * 2.0)
    assert anx_gap > cheer_gap
    # recovery: the anxious agent needs five times as long (900 s vs 180 s)
    assert anxious.resilience / cheerful.resilience == pytest.approx(5.0)
