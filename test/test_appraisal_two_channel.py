"""Positivity and negativity are separate channels of the appraisal map.

Expected outcomes come from the sources, not from the code:

* Scherer (1993), GENESE, Cognition & Emotion 7, Table 2, pp. 332-333: the
  predicted level of each stimulus evaluation check for 14 emotions.
* Scherer & Meuleman (2013), PLOS ONE, Table 1 (PMC3590138).
* Larsen, McGraw & Cacioppo (2001), JPSP 81(4), 684-696: people can feel
  happy and sad at the same time.

The sources give ordinal levels, not numbers. The test maps them with
``LEVEL`` (v low=0.1, low=0.3, medium=0.5, high=0.7, v high=0.9; "open" is
unspecified, so the field stays ``None``) and asserts inequalities only.
"""
import dataclasses

import pytest

from emotion_algebra import Appraisal, appraisal_to_affect

LEVEL = {"v low": 0.1, "low": 0.3, "medium": 0.5, "high": 0.7, "v high": 0.9}


def _mean(*levels):
    vals = [LEVEL[x] for x in levels if x != "open"]
    return sum(vals) / len(vals) if vals else None


def _lvl(x):
    return None if x == "open" else LEVEL[x]


# Each row: levels copied from Scherer 1993 Table 2.
#   pleas = intrinsic pleasantness; cond = conduciveness (obstruct = low,
#   conducive = high, v conducive = v high); power/control/adjust = coping
#   potential checks; agent = the "Cause: Agent" row only (not "Cause:
#   Motive"): self=1.0, other=0.5, oth/nat (other or nature) = 0.25, the
#   midpoint of other (0.5) and circumstance (0.0); "open" leaves the field
#   at its neutral default (None). ext/int = compatibility with
#   external/internal standards.
ROWS = {
    # p. 332
    "ENJ/HAP": dict(pleas="high", cond="high", control="open", power="open",
                    adjust="high", agent=None, ext="open", int_="open"),
    "ELA/JOY": dict(pleas="open", cond="v high", control="open", power="open",
                    adjust="medium", agent=None, ext="open", int_="open"),
    "DISP/DISG": dict(pleas="v low", cond="open", control="open", power="open",
                      adjust="open", agent=None, ext="open", int_="open"),
    "CON/SCO": dict(pleas="open", cond="open", control="high", power="low",
                    adjust="high", agent=0.5, ext="v low", int_="v low"),
    "SAD/DEJ": dict(pleas="open", cond="low", control="v low", power="v low",
                    adjust="medium", agent=None, ext="open", int_="open"),
    "DESPAIR": dict(pleas="open", cond="low", control="v low", power="v low",
                    adjust="v low", agent=0.25, ext="open", int_="open"),
    "ANX/WOR": dict(pleas="open", cond="low", control="open", power="low",
                    adjust="medium", agent=0.25, ext="open", int_="open"),
    # p. 333
    "FEAR": dict(pleas="low", cond="low", control="open", power="v low",
                 adjust="low", agent=0.25, ext="open", int_="open"),
    "RAGE/HOA": dict(pleas="open", cond="low", control="high", power="high",
                     adjust="high", agent=0.5, ext="open", int_="open"),
    "SHAME": dict(pleas="open", cond="open", control="open", power="open",
                  adjust="medium", agent=1.0, ext="open", int_="v low"),
    "GUILT": dict(pleas="open", cond="high", control="open", power="open",
                  adjust="medium", agent=1.0, ext="v low", int_="v low"),
    "PRIDE": dict(pleas="open", cond="high", control="open", power="open",
                  adjust="high", agent=1.0, ext="high", int_="v high"),
    "BORE/IND": dict(pleas="open", cond="open", control="medium",
                     power="medium", adjust="high", agent=None, ext="open",
                     int_="open"),
    "IRR/COA": dict(pleas="open", cond="low", control="high", power="medium",
                    adjust="high", agent=None, ext="low", int_="low"),
}


def appraisal_for(name):
    r = ROWS[name]
    return Appraisal(
        goal_congruence=_lvl(r["cond"]),
        intrinsic_pleasantness=_lvl(r["pleas"]),
        coping_potential=_mean(r["control"], r["power"], r["adjust"]),
        agency=r["agent"],
        norm_compatibility=_mean(r["ext"], r["int_"]),
    )


def affect(name):
    return appraisal_to_affect(appraisal_for(name))


@pytest.mark.parametrize("name", ["ENJ/HAP", "ELA/JOY", "PRIDE"])
def test_positive_emotions_have_more_positivity(name):
    a = affect(name)
    assert a.positivity > a.negativity


@pytest.mark.parametrize("name", [
    "DISP/DISG", "CON/SCO", "SAD/DEJ", "DESPAIR", "ANX/WOR", "FEAR",
    "RAGE/HOA", "SHAME", "IRR/COA",
])
def test_negative_emotions_have_more_negativity(name):
    a = affect(name)
    assert a.negativity > a.positivity


@pytest.mark.parametrize("name", [
    "SAD/DEJ", "DESPAIR", "ANX/WOR", "FEAR",
])
def test_low_power_emotions_have_potency_below_neutral(name):
    # Table 2: power low or very low.
    assert affect(name).potency < 0.0


@pytest.mark.parametrize("name", ["CON/SCO", "RAGE/HOA", "PRIDE", "IRR/COA"])
def test_high_control_emotions_have_potency_above_neutral(name):
    # Table 2: control and adjustment high.
    assert affect(name).potency > 0.0


def test_guilt_is_mixed():
    # Table 2 p. 333: conduciveness high, internal and external standards v low.
    a = affect("GUILT")
    assert a.positivity > 0.0
    assert a.negativity > a.positivity


def test_rage_is_more_potent_than_fear():
    assert affect("RAGE/HOA").potency > affect("FEAR").potency


def test_bore_has_no_valence():
    a = affect("BORE/IND")
    assert a.positivity == 0.0 and a.negativity == 0.0


def test_meuleman_table_1_potency_order():
    # Table 1 power: Rage high, Fear very low, Sadness very low.
    rage = Appraisal(goal_congruence=0.3, coping_potential=_mean("high", "high", "high"),
                     agency=0.5, norm_compatibility=LEVEL["low"])
    fear = Appraisal(goal_congruence=0.3, intrinsic_pleasantness=0.3,
                     coping_potential=_mean("open", "v low", "low"), agency=0.5)
    sadness = Appraisal(goal_congruence=0.3,
                        coping_potential=_mean("v low", "v low", "medium"),
                        agency=0.0)
    pr, pf, ps = (appraisal_to_affect(x).potency for x in (rage, fear, sadness))
    assert pr > pf
    assert pf < 0.0 and ps < 0.0


def test_graduation_is_mixed():
    # Larsen, McGraw & Cacioppo 2001: graduating students felt happy and sad.
    graduation = Appraisal(goal_congruence=0.9, intrinsic_pleasantness=0.2)
    a = appraisal_to_affect(graduation)
    assert min(a.positivity, a.negativity) > 0.0


def test_pleasant_but_goal_obstructive_is_mixed():
    a = appraisal_to_affect(
        Appraisal(goal_congruence=0.1, intrinsic_pleasantness=0.9))
    assert min(a.positivity, a.negativity) > 0.0


def test_goal_conducive_but_norm_violating_is_mixed():
    a = appraisal_to_affect(
        Appraisal(goal_congruence=0.9, norm_compatibility=0.1))
    assert min(a.positivity, a.negativity) > 0.0


def test_neutral_pleasantness_and_goal_give_no_valence():
    a = appraisal_to_affect(Appraisal())
    assert a.positivity == 0.0 and a.negativity == 0.0 and a.potency == 0.0


_PERTURB = {
    "novelty": ("unpredictability", 0.9),
    "goal_relevance": ("arousal", 0.9),
    "goal_congruence": ("positivity", 0.9),
    "agency": ("potency", 1.0),
    "coping_potential": ("potency", 0.9),
    "intrinsic_pleasantness": ("positivity", 0.9),
    "norm_compatibility": ("negativity", 0.1),
}


def test_every_field_is_covered_by_the_perturbation_table():
    assert {f.name for f in dataclasses.fields(Appraisal)} == set(_PERTURB)


@pytest.mark.parametrize("field", sorted(_PERTURB))
def test_every_field_changes_the_output(field):
    axis, value = _PERTURB[field]
    base = appraisal_to_affect(Appraisal())
    moved = appraisal_to_affect(Appraisal(**{field: value}))
    assert getattr(moved, axis) != getattr(base, axis)


def test_agency_alone_moves_potency_toward_the_agent():
    low = appraisal_to_affect(Appraisal(agency="circumstance")).potency
    high = appraisal_to_affect(Appraisal(agency="self")).potency
    assert low < 0.0 < high
