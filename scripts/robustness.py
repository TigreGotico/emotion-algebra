"""Which of this library's claims survive if its guessed numbers are wrong?

Most registered constants are not backed by data or a publication (see
:mod:`emotion_algebra.provenance`). The data that would fit them is not
obtainable — the GRID coordinates are unpublished, Smith & Ellsworth's and
Frijda's tables are paywalled.

You cannot validate a constant you have no data for. You **can** find out which
of your conclusions depend on it.

So: scale every guessed constant that a claim depends on by a random factor, evaluate
the claims again, and count how often each still holds. ``UNREAD`` names the
guessed constants that no claim depends on. The verdicts:

``EARNED``
    Some values of the constants break the claim, and at least 90% of the draws
    do not. The claim is robust to our guesses. That is not evidence about people.
``by construction``
    The run cannot count for or against the claim. It holds for every positive
    size of the constants, or it reads fitted coordinates that the run does not
    perturb, or it reads back a constant that was chosen to make it true. ``BY_CONSTRUCTION`` gives the
    reason for each.
``fragile`` / ``NOT EARNED``
    Fewer than 90% / 50% of the draws keep it. It is an artefact of chosen
    coefficients, and the documentation must not assert it as a finding.

Each share is an estimate, printed with its Wilson interval at two standard errors.
A claim with a limit inside its interval gets the verdicts on both sides, because
another seed can put it on the other side.

    python scripts/robustness.py [--runs 1000] [--spread 0.5] [--seed 0]

The output for the default arguments is committed to ``docs/evidence.md``.
"""
from __future__ import annotations

import argparse
import copy
from importlib import import_module
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

import emotion_algebra.homeostasis as H
import emotion_algebra.neuro as N
import emotion_algebra.prototypes as P
import emotion_algebra.readout as R
import emotion_algebra.tendency as T
from emotion_algebra import provenance
from emotion_algebra.affect import AffectState
from emotion_algebra.appraisal import Appraisal, appraisal_to_affect

# ---------------------------------------------------------------------------
# The claims. Every one of these is asserted somewhere in the docs or the tests.
#
# Function defaults bind at import, so a claim passes each perturbed constant
# explicitly instead of relying on a default.
# ---------------------------------------------------------------------------


def _risk(state: AffectState) -> float:
    """Lerner & Keltner's appraisal-tendency mechanism. Note: no valence term."""
    return 0.5 * ((1.0 - state.potency) / 2.0) + 0.5 * state.unpredictability


def _induce(coping: float, novelty: float, congruence: float = 0.0,
            relevance: float = 0.9) -> AffectState:
    return appraisal_to_affect(
        Appraisal(goal_relevance=relevance, goal_congruence=congruence,
                  coping_potential=coping, novelty=novelty)
    )


def _at_rest(state: AffectState) -> bool:
    return H.at_rest(state, H.SET_POINT, H.REST_TOLERANCE)


def _rise(axis: str) -> float:
    """How far a push of 0.3 on *axis* moves that axis from the set point."""
    moved = H.perturb(H.SET_POINT, {axis: 0.3}, H.NEGATIVITY_BIAS)
    return getattr(moved, axis) - getattr(H.SET_POINT, axis)


def _chemistry(**levels: float) -> AffectState:
    baseline = {m: N.BASELINE_LEVEL for m in N.MODULATORS}
    return N.NeuroState(**{**baseline, **levels}).to_affect()


CLAIMS: Dict[str, Callable[[], bool]] = {
    # --- the crux: the reason the library exists ---
    "anger and fear separate on potency":
        lambda: P.prototype("anger").potency > 0 > P.prototype("fear").potency,

    "valence/arousal CANNOT separate anger from fear":
        lambda: (abs(P.prototype("anger").valence - P.prototype("fear").valence) < 0.2
                 and abs(P.prototype("anger").arousal - P.prototype("fear").arousal) < 0.2),

    "rage + terror -> distress, not neutrality":
        lambda: (lambda m: (not m.is_origin) and m.valence < -0.3 and m.arousal > 0.4)(
            P.prototype("rage").blend(P.prototype("terror"), 0.5)),

    # --- action readiness ---
    "anger approaches while being unpleasant":
        lambda: (T.action_readiness(P.prototype("anger"))["approach"]
                 > T.action_readiness(P.prototype("anger"))["avoidance"]
                 and P.prototype("anger").valence < 0),

    "anger -> antagonism":
        lambda: T.dominant_tendency(P.prototype("anger")) == "antagonism",
    "fear -> avoidance":
        lambda: T.dominant_tendency(P.prototype("fear")) == "avoidance",
    "sadness -> withdrawal":
        lambda: T.dominant_tendency(P.prototype("sadness")) == "withdrawal",
    "grief -> withdrawal":
        lambda: T.dominant_tendency(P.prototype("grief")) == "withdrawal",
    "disgust -> rejection":
        lambda: T.dominant_tendency(P.prototype("disgust")) == "rejection",
    "surprise -> attending":
        lambda: T.dominant_tendency(P.prototype("surprise")) == "attending",
    "shame -> withdrawal":
        lambda: T.dominant_tendency(P.prototype("shame")) == "withdrawal",
    "joy -> affiliation":
        lambda: T.dominant_tendency(P.prototype("joy")) == "affiliation",
    "at the set point, nothing is demanded (rest)":
        lambda: T.dominant_tendency(H.SET_POINT) == "rest",

    # --- appraisal ---
    "coping alone flips anger and fear":
        lambda: (_induce(0.9, 0.2).potency > 0 > _induce(0.1, 0.8).potency
                 and _induce(0.9, 0.2).valence < 0 and _induce(0.1, 0.8).valence < 0),

    # --- Lerner & Keltner (2001) ---
    "L&K: anger judges risk lower than fear":
        lambda: _risk(_induce(0.9, 0.2)) < _risk(_induce(0.1, 0.8)),
    "L&K: anger patterns with happiness, not fear":
        lambda: (abs(_risk(_induce(0.9, 0.2)) - _risk(_induce(0.8, 0.2, 1.0, 0.8)))
                 < abs(_risk(_induce(0.9, 0.2)) - _risk(_induce(0.1, 0.8)))),

    # --- homeostasis ---
    "rest is NOT the origin":
        lambda: not _at_rest(AffectState()),
    "rest is mildly positive (the positivity offset)":
        lambda: H.SET_POINT.valence > 0,
    "every state relaxes home":
        lambda: _at_rest(H.relax(P.prototype("terror"), dt=100 * H.DEFAULT_HALF_LIFE,
                                 half_life=H.DEFAULT_HALF_LIFE, toward=H.SET_POINT)),
    "bad news lands harder than good (negativity bias)":
        lambda: _rise("negativity") > _rise("positivity"),

    # --- neurochemistry ---
    "coping chemistry flips anger and fear under identical threat":
        lambda: (_chemistry(noradrenaline=0.95, cortisol=0.95, dopamine=0.15).potency < 0
                 < _chemistry(noradrenaline=0.95, cortisol=0.95, dopamine=0.85, testosterone=0.9).potency),

    # --- readout ---
    "every prototype names itself":
        lambda: all(R.dominant(P.prototype(n)) == n for n in P.PROTOTYPES),
}


#: Claims that the run cannot test, and why. They may still be true and useful;
#: a survival rate is just not evidence for them.
BY_CONSTRUCTION: Dict[str, str] = {
    "anger and fear separate on potency":
        "reads back the signs given to the two prototypes; scaling keeps a sign",
    "valence/arousal CANNOT separate anger from fear":
        "reads fitted coordinates only, and the run does not perturb those",
    "rage + terror -> distress, not neutrality":
        "valence and arousal of the blend come from fitted coordinates only",
    "anger approaches while being unpleasant":
        "avoidance is a product with max(0, -potency), so it is 0 for anger",
    "coping alone flips anger and fear":
        "potency has the sign of (coping - 0.5) for any positive weight",
    "L&K: anger judges risk lower than fear":
        "the anger input has more coping and less novelty; risk is monotone in both",
    "L&K: anger patterns with happiness, not fear":
        "the inputs of anger and happiness are closer on coping and equal on novelty",
    "rest is NOT the origin":
        "reads back SET_POINT and REST_TOLERANCE",
    "rest is mildly positive (the positivity offset)":
        "reads back the positivity and negativity of SET_POINT",
    "bad news lands harder than good (negativity bias)":
        "reads back NEGATIVITY_BIAS, which was chosen above 1",
    "every state relaxes home":
        "exponential decay reaches its target for any half-life, given enough time",
    "every prototype names itself":
        "the nearest prototype to a prototype is itself, at distance 0",
}

# ---------------------------------------------------------------------------
# Perturbation. Everything the provenance registry calls a guess.
# ---------------------------------------------------------------------------

#: Guessed constants that no claim depends on: to scale one of them changes no
#: number that a claim compares.
UNREAD: Dict[str, str] = {
    "appraisal.APPRAISAL_COEFFS": "legacy Hourglass view only",
    "appraisal.AROUSAL_MIDPOINT": "the appraisal claims do not compare arousal",
    "appraisal.AROUSAL_STEPS": "the appraisal claims do not compare arousal",
    "appraisal.Appraisal.to_float": "a judgement for novelty only, and the claims set novelty",
    "appraisal.NEGATIVITY_NORM_WEIGHT": "the claims leave norm_compatibility unset",
    "appraisal.NEGATIVITY_UNPLEASANTNESS_WEIGHT": "the claims leave pleasantness unset",
    "appraisal.POSITIVITY_GOAL_WEIGHT": "the claims compare no positivity from a conducive event",
    "appraisal.POSITIVITY_PLEASANTNESS_WEIGHT": "the claims leave pleasantness unset",
    "appraisal.POTENCY_AGENCY_WEIGHT": "the claims leave agency unset",
    "appraisal._FIELD_CATEGORICAL": "the claims give numeric checks",
    "appraisal._FloatAppraisal": "to_float sets every field",
    "appraisal._LEGACY_DELTA_SCALE": "legacy delta functions only",
    "appraisal.float_emotion_to_neuro_deltas": "deprecated legacy function",
    "homeostasis.DEFAULT_HALF_LIFE": "the relaxation claim waits 100 half-lives, whatever their length",
    "lang.SATURATION_CAPS": "text layer only",
    "neural.SATURATION_CAPS": "text layer only",
    "pad._DOMINANCE_WEIGHTS": "legacy Hourglass view only",
    "readout.TEMPERATURE": "softens label(); dominant() does not use it",
}

#: ``prototypes.PROTOTYPES`` mixes fitted and guessed axes; only these are guesses.
GUESSED_PROTOTYPE_AXES = ("potency", "unpredictability")


def _resolve(locator: str) -> Tuple[Any, str]:
    """The object that holds the constant at *locator*, and its name there."""
    module, _, name = locator.rpartition(".")
    return import_module(f"emotion_algebra.{module}"), name


def _targets() -> List[Tuple[Any, str]]:
    """``(module, name)`` of every guessed constant that a claim depends on."""
    locators = {c.locator for c in provenance.guessed() if c.key not in UNREAD}
    return [_resolve(locator) for locator in sorted(locators)]


def _scaled(value: Any, draw: Callable[[], float], axes: Tuple[str, ...] = N.CORE_AXES) -> Any:
    """*value* with every number in it multiplied by its own factor from *draw*."""
    if isinstance(value, dict):
        return {k: _scaled(v, draw, axes) for k, v in value.items()}
    if isinstance(value, AffectState):
        return value.with_(**{
            a: float(np.clip(getattr(value, a) * draw(), -1.0 if a == "potency" else 0.0, 1.0))
            for a in axes
        })
    if isinstance(value, int):  # REST_FALLOFF, an exponent
        return max(1, round(value * draw()))
    return value * draw()


def _perturb(draw: Callable[[], float]) -> None:
    for module, name in _targets():
        value = getattr(module, name)
        if value is P.PROTOTYPES:
            value.update(_scaled(value, draw, GUESSED_PROTOTYPE_AXES))
        elif isinstance(value, dict):  # in place: other modules hold the same dict
            value.update(_scaled(value, draw))
        else:
            setattr(module, name, _scaled(value, draw))
    N.BASELINE_LEVEL = min(1.0, N.BASELINE_LEVEL)


def _snapshot() -> List[Tuple[Any, str, Any]]:
    return [(m, n, copy.deepcopy(getattr(m, n))) for m, n in _targets()]


def _restore(snapshot: List[Tuple[Any, str, Any]]) -> None:
    for module, name, value in snapshot:
        live = getattr(module, name)
        if isinstance(live, dict):
            live.update(copy.deepcopy(value))
        else:
            setattr(module, name, value)


def survival(runs: int, draw: Callable[[], float]) -> Dict[str, float]:
    """The share of *runs* in which each claim holds, each run drawn afresh."""
    baseline = _snapshot()
    held = {name: 0 for name in CLAIMS}
    try:
        for _ in range(runs):
            _perturb(draw)
            for name, claim in CLAIMS.items():
                held[name] += bool(claim())
            _restore(baseline)
    finally:
        _restore(baseline)
    return {name: n / runs for name, n in held.items()}


def interval(share: float, runs: int) -> Tuple[float, float]:
    """The Wilson interval (z = 2) of a *share* counted over *runs* draws."""
    centre = share + 2.0 / runs
    half = 2.0 * (share * (1.0 - share) / runs + 1.0 / runs ** 2) ** 0.5
    scale = 1.0 + 4.0 / runs
    return (centre - half) / scale, (centre + half) / scale


def verdict(name: str, share: float, runs: int, threshold: float = 0.90) -> str:
    """The verdict on claim *name*, which held in *share* of *runs* draws."""
    if not CLAIMS[name]():
        return "BROKEN (fails even unperturbed!)"
    if name in BY_CONSTRUCTION:
        return "by construction"
    low, high = interval(share, runs)
    earned, half = low < threshold < high, low < 0.5 < high
    if earned and half:
        return ("EARNED, fragile or NOT EARNED "
                f"({threshold:.0%} and 50% limits are within the sampling error)")
    if earned:
        return f"EARNED or fragile ({threshold:.0%} limit is within the sampling error)"
    if half:
        return "fragile or NOT EARNED (50% limit is within the sampling error)"
    if share >= threshold:
        return "EARNED"
    return "fragile" if share >= 0.5 else "NOT EARNED — an artefact of a chosen number"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--spread", type=float, default=0.5, help="e.g. 0.5 = +/-50%%")
    ap.add_argument("--threshold", type=float, default=0.90,
                    help="below this, a claim is not earned")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.runs < 1:
        ap.error("--runs must be at least 1")
    if not 0.0 < args.spread < 1.0:
        ap.error("--spread must be between 0 and 1: a factor of 0 or less removes a constant")

    rng = np.random.default_rng(args.seed)
    shares = survival(args.runs, lambda: rng.uniform(1.0 - args.spread, 1.0 + args.spread))
    verdicts = {name: verdict(name, shares[name], args.runs, args.threshold) for name in CLAIMS}

    guessed = len(provenance.guessed())
    print(f"ROBUSTNESS  ({args.runs} runs, seed {args.seed}, ±{args.spread:.0%} on the "
          f"{guessed - len(UNREAD)} guessed constants that a claim depends on; "
          f"{guessed} of {len(provenance.all_constants())} registered are guessed)\n")

    width = max(len(n) for n in CLAIMS)
    order = sorted(CLAIMS, key=lambda n: (verdicts[n] == "by construction", -shares[n]))
    for name in order:
        low, high = interval(shares[name], args.runs)
        print(f"  {name:<{width}}  {shares[name]:6.1%} ({low:6.1%} to {high:6.1%})  "
              f"{verdicts[name]}")

    tally = list(verdicts.values())
    print(f"\nOf {len(CLAIMS)} claims, {tally.count('EARNED')} are earned (hold in "
          f"≥{args.threshold:.0%} of perturbations) and {tally.count('by construction')} "
          "are true by construction:")
    for name in order:
        if verdicts[name] == "by construction":
            print(f"  - {name}: {BY_CONSTRUCTION[name]}")
    print("\nThe rest depend on numbers we chose, and must not be asserted as")
    print("findings without that caveat.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
