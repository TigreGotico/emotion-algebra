"""Where every number in this library came from.

:mod:`emotion_algebra.evidence` grades the *theories* — it will tell you that
Plutchik's antipodal wheel is a ``METAPHOR`` and that Lövheim's cube was never
tested.  That is only half an audit.  It says nothing about the fact that
``NEGATIVITY_BIAS = 1.5`` was chosen by hand.

This module records where each number came from.  ``test/test_provenance.py``
checks the register in both directions.  In ``homeostasis``, ``tendency``,
``appraisal``, ``neuro`` and ``affect`` every number needs a row, inside functions
too, except 0, 1 and subscripts.  In the rest of the package every public
module-level number needs one, or a place on the list of structural names in that
test.  And every row must name a constant that exists.

    >>> from emotion_algebra import provenance
    >>> provenance.of("homeostasis.NEGATIVITY_BIAS").trustworthy
    False
    >>> provenance.of("homeostasis.NEGATIVITY_BIAS") in provenance.guessed()
    True
    >>> provenance.counts()["assumed"]     # a bare number with no reason at all
    0

The uncomfortable summary
-------------------------
Most of these numbers are **not** fitted to anything, and could not be: the data
that would fit them is not obtainable.  The GRID per-emotion coordinates are, by
the source paper's own footnote, unpublished and available only on request from
the author.  Smith & Ellsworth's appraisal table and Frijda's action-readiness
table are paywalled.

So this module does not pretend the numbers are earned.  It records that they are
not, names each one, and — together with ``scripts/robustness.py`` — measures
**which of the library's claims actually depend on them.**  A claim that only
holds for the coefficients someone happened to pick is not a claim.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from emotion_algebra._compat import StrEnum


class Provenance(StrEnum):
    """Where a number came from, from strongest to weakest."""

    #: Derived from a dataset. The record names the script that did it, except for
    #: ``neural.PROBE``, whose script is not in the repository.
    FITTED = "fitted"

    #: Copied verbatim from a named published table or formula.
    PUBLISHED = "published"

    #: A judgement call, with a stated rationale. The literature typically fixes
    #: the *sign* or the *ordering*; the magnitude is ours.
    CALIBRATED = "calibrated"

    #: Fixed by definition: a scale midpoint, a unit conversion, a print
    #: tolerance. There is nothing to fit, so it is not a guess.
    STRUCTURAL = "structural"

    #: No basis. Not a citation, not a fit, not a rationale — just a number.
    #: **Every one of these is a bug.** They must be justified, derived, or
    #: deleted, and a test asserts there are none left.
    ASSUMED = "assumed"


#: Provenances under which a number is not a guess.
TRUSTWORTHY = frozenset(
    {Provenance.FITTED, Provenance.PUBLISHED, Provenance.STRUCTURAL}
)


@dataclass(frozen=True)
class Constant:
    """The provenance of one number."""

    key: str
    value: Any
    provenance: Provenance
    cite: str
    note: str = ""
    #: ``module.name`` of the object that holds the number. Differs from *key*
    #: when a row covers one part of a table, or numbers inside a function.
    locator: str = ""

    @property
    def trustworthy(self) -> bool:
        """``True`` when the number rests on data, a publication or a definition."""
        return self.provenance in TRUSTWORTHY

    def __str__(self) -> str:
        return f"[{self.provenance.upper()}] {self.key} = {self.value!r}"


_REGISTRY: Dict[str, Constant] = {}


def register_constant(
    key: str,
    value: Any,
    provenance: Provenance,
    cite: str,
    note: str = "",
    locator: str = "",
) -> Constant:
    """Record where a number came from.

    Parameters
    ----------
    key:
        Dotted name, e.g. ``"homeostasis.NEGATIVITY_BIAS"``.
    value:
        The number itself (or a dict/tuple of them, for a table).
    provenance:
        Its :class:`Provenance`.
    cite:
        The script that fitted it, the table it was copied from, or — for
        ``ASSUMED`` — a plain statement that there is no source.
    note:
        What is actually known. For a ``CALIBRATED`` number this is usually
        "the literature fixes the sign; the magnitude is ours".
    locator:
        ``module.name`` of the object that holds the number. Defaults to *key*.

    Raises
    ------
    ValueError
        If the key is already registered, or the citation is empty.
    """
    if key in _REGISTRY:
        raise ValueError(f"constant already registered: {key!r}")
    if not cite.strip():
        raise ValueError(f"{key!r} needs a citation — even 'no source' is a citation")
    entry = Constant(
        key=key, value=value, provenance=Provenance(provenance),
        cite=cite.strip(), note=note.strip(), locator=locator or key,
    )
    _REGISTRY[key] = entry
    return entry


def of(key: str) -> Constant:
    """The provenance record for *key*.

    Raises
    ------
    KeyError
        If *key* is not registered.
    """
    if key not in _REGISTRY:
        raise KeyError(f"unregistered constant: {key!r}")
    return _REGISTRY[key]


def all_constants() -> Dict[str, Constant]:
    """Every registered number."""
    return dict(_REGISTRY)


def by_provenance(provenance: Provenance) -> List[Constant]:
    """Every constant at *provenance*, sorted by key."""
    return sorted(
        (c for c in _REGISTRY.values() if c.provenance == Provenance(provenance)),
        key=lambda c: c.key,
    )


def counts() -> Dict[str, int]:
    """How many constants sit at each provenance."""
    return {p.value: len(by_provenance(p)) for p in Provenance}


def guessed() -> List[Constant]:
    """Every number that is **not** backed by data, a publication or a definition.

    ``scripts/robustness.py`` perturbs the ones that its claims read, and names
    the ones that they do not.
    """
    return sorted(
        (c for c in _REGISTRY.values() if not c.trustworthy),
        key=lambda c: c.key,
    )


def report() -> str:
    """The full audit, grouped by provenance."""
    order = [
        Provenance.FITTED,
        Provenance.PUBLISHED,
        Provenance.CALIBRATED,
        Provenance.STRUCTURAL,
        Provenance.ASSUMED,
    ]
    n = len(_REGISTRY)
    lines = [
        "emotion-algebra — where the numbers came from",
        "=" * 45,
        "",
        f"{n} registered constants.  {len(guessed())} of them are not backed by "
        f"data, a publication or a definition.",
        "",
    ]
    for p in order:
        entries = by_provenance(p)
        if not entries:
            continue
        lines.append(f"{p.upper()}  ({len(entries)})")
        for c in entries:
            lines.append(f"  {c.key} = {c.value!r}")
            lines.append(f"      source: {c.cite}")
            if c.note:
                lines.append(f"      known : {c.note}")
        lines.append("")
    if not by_provenance(Provenance.ASSUMED):
        lines.append("No ASSUMED constants remain.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The register.
#
# Ordered by module.  Read the ASSUMED section first — those are the ones with
# nothing behind them at all.
# ---------------------------------------------------------------------------

_WARRINER = (
    "FITTED by scripts/validate/calibrate_prototypes.py from Warriner, Kuperman "
    "& Brysbaert (2013), Norms of valence, arousal and dominance for 13,915 "
    "English lemmas, Behav. Res. Methods 45:1191-1207."
)

register_constant(
    "prototypes.valence",
    "26 emotions x positivity/negativity",
    Provenance.FITTED,
    cite=_WARRINER,
    note="Taken directly from the human means, rescaled from the 1-9 scale. "
         "Correlating these back against Warriner would be circular; any honest "
         "evaluation uses held-out data.",
    locator="prototypes.PROTOTYPES",
)

register_constant(
    "prototypes.arousal",
    "26 emotions x arousal",
    Provenance.FITTED,
    cite=_WARRINER,
    note="As above.",
    locator="prototypes.PROTOTYPES",
)

register_constant(
    "prototypes.potency",
    "26 emotions x potency",
    Provenance.CALIBRATED,
    cite="Reasoned from the appraisal literature (Smith & Ellsworth 1985; "
         "Roseman 1996; Lerner & Keltner 2001). Their numeric tables are "
         "paywalled and could not be obtained, so the values are not fitted.",
    note="The literature fixes the ORDERING (anger above fear) and that ordering "
         "holds in human data too. The MAGNITUDES are ours. Note potency means "
         "appraised COPING, which is not PAD's felt dominance — they correlate "
         "at only r=0.46. See evidence key 'pad.dominance'.",
    locator="prototypes.PROTOTYPES",
)

register_constant(
    "prototypes.unpredictability",
    "26 emotions x unpredictability",
    Provenance.CALIBRATED,
    cite="Reasoned from the appraisal literature. Warriner measures no such "
         "axis, and the GRID coordinates that would fit it are unpublished "
         "(Fontaine et al. 2007, footnote 3: available on request from the "
         "author).",
    note="The LEAST supported axis in the library. Nothing validates these 26 "
         "numbers. The ordering (fear and surprise high, anger low) is what the "
         "certainty literature implies; the magnitudes are invented.",
    locator="prototypes.PROTOTYPES",
)

_FRIJDA = (
    "Frijda, Kuipers & ter Schure (1989) rate emotion words against 16 readiness "
    "modes (word count unverified; secondary abstracts say 32 emotional states). "
    "The table that would fit these is paywalled (403). The "
    "coefficients were tuned until the prototypes produced the readiness modes "
    "the literature describes, which is calibration against our own "
    "expectations, not against data."
)

_NEURO_NOTE = (
    "The literature fixes the SIGN and the ORDERING of each loading — that "
    "dopamine drives approach, that noradrenaline drives arousal and unexpected "
    "uncertainty. It fixes no magnitude. No dataset maps neuromodulators onto "
    "these axes, so none of these weights is fitted."
)

register_constant(
    "neuro.LOADINGS",
    "7 modulators x axis weights (19 numbers)",
    Provenance.CALIBRATED,
    cite="Signs and roles from Schultz, Dayan & Montague (1997); Aston-Jones & "
         "Cohen (2005); Yu & Dayan (2005); Doya (2002). Magnitudes: ours.",
    note=_NEURO_NOTE,
)

register_constant(
    "neuro.BASELINE_LEVEL",
    0.5,
    Provenance.CALIBRATED,
    cite="A convention, not a measurement: the midpoint of [0, 1].",
    note="Every modulator is expressed RELATIVE to the individual's own "
         "baseline, so 0.5 is a coordinate choice rather than a concentration.",
)

register_constant(
    "appraisal.APPRAISAL_COEFFS",
    "10 SEC->axis gains",
    Provenance.CALIBRATED,
    cite="Scherer's Component Process Model predicts the DIRECTION and relative "
         "ordering of appraisal effects, not their magnitudes — the CPM is a "
         "qualitative theory.",
    note="Each magnitude was fitted to reproduce the orderings the theory does "
         "predict, against the modal-emotion fixtures in test/test_appraisal.py. "
         "That is calibration against our own expectations, not against data.",
)

register_constant(
    "homeostasis.SET_POINT",
    "5 axis values",
    Provenance.CALIBRATED,
    cite="The positivity offset is ESTABLISHED in DIRECTION (Cacioppo & "
         "Berntson's evaluative space model): at rest, positivity exceeds "
         "negativity. No portable magnitude exists — the studies located use "
         "incompatible scales (Ito et al. 1998 vs later work), so nothing "
         "transfers.",
    note="Direction: evidenced. Magnitude: ours. This is why an agent at rest "
         "explores rather than sitting inert.",
)

register_constant(
    "homeostasis.NEGATIVITY_BIAS",
    1.5,
    Provenance.CALIBRATED,
    cite="NO SOURCE. 'Bad is stronger than good' (Baumeister, Bratslavsky, "
         "Finkenauer & Vohs 2001) is a NARRATIVE REVIEW and reports no ratio. "
         "The familiar '~2x' is Kahneman & Tversky's loss-aversion lambda "
         "(~2.25), fitted to MONETARY GAMBLES — a different domain, and not "
         "established for affective weighting.",
    note="The direction is well-evidenced: negative events weigh more. The "
         "magnitude 1.5 is invented, and citing the negativity-bias literature "
         "for it would be borrowing a number that literature does not contain.",
)

register_constant(
    "homeostasis.DEFAULT_HALF_LIFE",
    300.0,
    Provenance.CALIBRATED,
    cite="NO SOURCE. Emotion-duration data exists (Verduyn & Lavrijsen 2015 "
         "report sadness as longest-lasting) but the per-emotion durations are "
         "paywalled and could not be verified.",
    note="Seconds. An arbitrary default, exposed as a parameter precisely "
         "because it is arbitrary — set it to whatever your tick rate needs. "
         "Nothing in the library depends on this value being right.",
)

register_constant(
    "homeostasis.REST_TOLERANCE",
    0.1,
    Provenance.CALIBRATED,
    cite="A threshold on the core's own metric, not a measured quantity.",
    note="How close to the set point counts as 'at rest'. 0.1 is roughly 5% of "
         "the space's diameter.",
)

register_constant(
    "readout.TEMPERATURE",
    0.25,
    Provenance.CALIBRATED,
    cite="No source. Chosen so a prototype reads as itself with a clear margin "
         "while its true neighbours stay visibly non-zero.",
    note="Controls only how SHARP the label distribution is, never which label "
         "wins. The argmax is invariant to it.",
)

register_constant(
    "pad._DOMINANCE_WEIGHTS",
    {"sensitivity": 0.60, "aptitude": 0.30, "attention": 0.10},
    Provenance.CALIBRATED,
    cite="Anchored on the most-replicated fact about dominance: anger is "
         "dominant, fear is submissive (Mehrabian 1996), so Sensitivity carries "
         "it and is the only signed term.",
    note="Only used by the Hourglass VIEW, which is graded METAPHOR. The core "
         "needs no such reconstruction: it has a potency axis.",
)

register_constant(
    "tendency.HOSTILE_APPROACH_SHARE",
    0.5,
    Provenance.CALIBRATED,
    cite="A neutral split, not a measurement. Antagonism is a KIND of approach — "
         "you move toward what you intend to attack — so an empowered-hostile "
         "drive legitimately appears in both modes.",
    note="One half asserts no view about which reading dominates. Any value in "
         "(0, 1) preserves the ordering the literature actually constrains.",
)

register_constant(
    "tendency.ORIENT_FLOOR",
    0.35,
    Provenance.CALIBRATED,
    cite="No source. An unexpected event turns your head even when you are "
         "entirely unaroused, so ATTENDING ramps from a floor rather than zero.",
    note="The floor's EXISTENCE is the claim; its height is ours.",
)

register_constant(
    "tendency.FLIGHT_URGENCY",
    2.0,
    Provenance.CALIBRATED,
    cite=_FRIJDA,
    note="Flight is the defining response of the whole fear family, so avoidance "
         "is weighted above the modes it competes with. The ORDERING is the "
         "claim; the factor is ours.",
)

register_constant(
    "tendency.REJECTION_WEIGHT",
    1.5,
    Provenance.CALIBRATED,
    cite=_FRIJDA,
    note="Separates rejection from antagonism by arousal: you attack what "
         "enrages you, you turn away from what merely revolts you.",
)

register_constant(
    "tendency.SUBMISSION_WEIGHT",
    0.35,
    Provenance.CALIBRATED,
    cite=_FRIJDA,
    note="Held BELOW withdrawal deliberately. A submission display is a SOCIAL "
         "act and the core has no social axis to condition it on, so it must not "
         "outrank the modes that the core can actually justify.",
)

register_constant(
    "tendency.REST_FALLOFF",
    4,
    Provenance.CALIBRATED,
    cite="No source. An exponent chosen so that rest falls away sharply once "
         "anything is happening.",
    note="A shallower exponent let REST outrank a live but MILD state (disgust), "
         "purely because the other modes are products of sub-unit numbers. This "
         "corrects an artefact of the scoring's shape, not a claim about people.",
)

register_constant(
    "neural.PROBE",
    "73 x 5 linear probe",
    Provenance.FITTED,
    cite="FITTED on GoEmotions (Demszky et al. 2020) for four axes, and on "
         "EmoBank's (Buechel & Hahn 2017) human arousal ratings for arousal. "
         "Held-out scores are reported in emotion_algebra/neural.py.",
    note="The only genuinely fitted machinery in the library besides the "
         "prototype valence/arousal.",
    locator="neural.PROBE_PATH",
)

register_constant(
    "neural.SATURATION_CAPS",
    {"punctuation": 5, "length": 50},
    Provenance.CALIBRATED,
    cite="Squashing constants, not measurements: they bound a count so one "
         "20-exclamation-mark message cannot dominate the feature.",
    note="The probe is fitted DOWNSTREAM of these, so their exact values are "
         "absorbed into the learned weights. No claim in the robustness report "
         "reads them.",
    locator="neural.typographic_features",
)

register_constant(
    "lang.SATURATION_CAPS",
    {"punctuation": 5, "length": 50, "kashida": 10},
    Provenance.CALIBRATED,
    cite="A squashing constant, not a measurement: it bounds the kashida count "
         "so one heavily-stretched word cannot saturate the channel, mirroring "
         "the punctuation caps in neural.SATURATION_CAPS.",
    note="Arabic has no capital letters, so the SHOUTING channel is realised by "
         "kashida (tatweel, U+0640) stretching instead. That the two are the "
         "same channel is a CLAIM about how emphasis is written, and the "
         "multilingual evaluation is what tests it. The bound itself is "
         "arbitrary and any probe fitted downstream absorbs it.",
)

register_constant(
    "multilingual.PROBE",
    "393 x 5 linear probe",
    Provenance.FITTED,
    cite="FITTED on ENGLISH ONLY, by scripts/validate/fit_multilingual_probe.py: "
         "valence/potency/unpredictability on GoEmotions (Demszky et al. 2020) "
         "label prototypes, arousal on EmoBank (Buechel & Hahn 2017) human "
         "ratings. Held out on EmoBank: valence r=+0.56, arousal r=+0.50.",
    note="Fitted on English and applied to Portuguese and Arabic ZERO-SHOT, "
         "relying on the encoder's cross-lingual alignment. That the mapping "
         "crosses is not assumed — it is measured on XED and reported per "
         "language in docs/evidence.md, INCLUDING where it fails. It transfers "
         "to Portuguese (potency d=+0.46, the dominant axis) and only PARTIALLY "
         "to Arabic (potency d=+0.28; unpredictability dominates instead). It is "
         "not fitted in-language: no human-rated Arabic VAD lexicon was "
         "located, and the European Portuguese norms of Soares et al. (2012) "
         "rate words, not sentences.",
    locator="multilingual.PROBE_PATH",
)

_TWO_CHANNEL_SRC = (
    "Scherer (1993), GENESE, Cognition & Emotion 7, Table 2 pp. 332-333 (14 emotions), and Scherer & Meuleman (2013), PLOS ONE, Table 1 (PMC3590138); Larsen, McGraw & Cacioppo (2001), JPSP 81(4) 684-696 for separable positive and negative channels. The sources give ordinal levels only, never numbers. Rows: "
)
_ORDINAL = (
    "Ordinal mapping used by test/test_appraisal_two_channel.py: v low=0.1, "
    "low=0.3, medium=0.5, high=0.7, v high=0.9; 'open' = unspecified."
)

register_constant(
    "appraisal.POSITIVITY_GOAL_WEIGHT", 0.75, Provenance.CALIBRATED,
    cite=_TWO_CHANNEL_SRC + "Conduciveness (Table 2, row 'Conduciveness').",
    note="ASSUMED magnitude: the sources fix that conduciveness drives positive "
         "outcomes, not its size. 0.75 is the goal weight the earlier "
         "single-channel formula already used. " + _ORDINAL,
)
register_constant(
    "appraisal.POSITIVITY_PLEASANTNESS_WEIGHT", 0.25, Provenance.CALIBRATED,
    cite=_TWO_CHANNEL_SRC + "Intrinsic pleasantness (Table 2, row 'Intrinsic "
    "pleasantness': ENJ/HAP high).",
    note="ASSUMED magnitude; 0.25 is the pleasantness weight the earlier "
         "single-channel formula used. " + _ORDINAL,
)
register_constant(
    "appraisal.NEGATIVITY_GOAL_WEIGHT", 0.75, Provenance.CALIBRATED,
    cite=_TWO_CHANNEL_SRC + "Obstructive conduciveness (Table 2: SAD/DEJ, "
    "DESPAIR, ANX/WOR, FEAR, RAGE/HOA; Meuleman Table 1: Rage, Fear, Sadness).",
    note="ASSUMED magnitude, mirrors the positive goal weight. " + _ORDINAL,
)
register_constant(
    "appraisal.NEGATIVITY_UNPLEASANTNESS_WEIGHT", 0.25, Provenance.CALIBRATED,
    cite=_TWO_CHANNEL_SRC + "Low intrinsic pleasantness (Table 2: DISP/DISG "
    "v low, FEAR low; Meuleman Table 1: Fear low).",
    note="ASSUMED magnitude, mirrors the positive pleasantness weight. " + _ORDINAL,
)
register_constant(
    "appraisal.NEGATIVITY_NORM_WEIGHT", 0.5, Provenance.CALIBRATED,
    cite=_TWO_CHANNEL_SRC + "Internal standards v low (Table 2 p. 333: "
    "SHAME, GUILT) and external standards v low (CON/SCO p. 332).",
    note="ASSUMED magnitude: norm violation alone must make negativity exceed "
         "positivity (SHAME, GUILT) without hiding a goal-conducive event. "
         "Larsen et al. 2001 show positive and negative affect can co-occur "
         "(mixed happy and sad after graduation, p. 684 abstract). " + _ORDINAL,
)
register_constant(
    "appraisal.POTENCY_COPING_WEIGHT", 0.75, Provenance.CALIBRATED,
    cite=_TWO_CHANNEL_SRC + "Power/control/adjustment (Table 2: RAGE/HOA power "
    "high, FEAR, SAD/DEJ, DESPAIR power v low; Meuleman Table 1: Rage power "
    "high, Fear and Sadness very low).",
    note="ASSUMED magnitude; Scherer fixes the order (high power: rage; very "
         "low: fear, sadness, despair). " + _ORDINAL,
)
register_constant(
    "appraisal.POTENCY_AGENCY_WEIGHT", 0.25, Provenance.CALIBRATED,
    cite=_TWO_CHANNEL_SRC + "Cause: agent (Table 2: PRIDE, SHAME, GUILT self; "
    "RAGE/HOA, CON/SCO other; DESPAIR oth/nat; ANX/WOR, FEAR oth/nat).",
    note="ASSUMED magnitude and agent scale (self=1.0, other=0.5, "
         "circumstance=0.0): the table lists agents but does not rank them by "
         "power. " + _ORDINAL,
)

_CPM_SRC = (
    "Scherer (2009), Phil Trans R Soc B 364:3459, Table 1 (CPM efferent "
    "predictions, adapted from Scherer 2001). "
)
register_constant(
    "appraisal.AROUSAL_MIDPOINT", 0.5, Provenance.CALIBRATED,
    cite=_CPM_SRC + "Table 1 gives directions of change, not a level.",
    note="ASSUMED: neutral arousal is the middle of [0, 1].",
)
register_constant(
    "appraisal.AROUSAL_STEPS", {
        "unpleasant": 0.1, "pleasant": -0.1, "obstructive": 0.1,
        "conducive": -0.1, "norm_incompatible": 0.1,
        "no_or_low_control": -0.2, "control_possible_low_power": 0.2,
    }, Provenance.CALIBRATED,
    cite=_CPM_SRC + "Direction per check. unpleasant: 'defense response, heart "
    "rate acceleration' (up); pleasant: 'heart rate deceleration' (down); "
    "conducive: 'trophotropic shift, rest and recovery' (down); obstructive: "
    "'ergotropic shift, preparation for action' (up; under 'urgency (how "
    "urgently do I need to react?) obstructive: activation/reactivity'); "
    "no or low control: "
    "'trophotropic dominance' (down); control possible/low power: 'extreme "
    "ergotropic dominance' (up); norm incompatible: 'ergotropic shift plus "
    "elements of unpleasantness and low power response' (up). Novelty and "
    "relevance: orienting response, no arousal direction. Scherer & Meuleman "
    "(2013), PLOS ONE, Table 1: goal relevance is high for joy, rage, fear and "
    "sadness alike.",
    note="ASSUMED: step size. The sources give the direction of each check, "
         "not its size. Each step is scaled by 2*|x - 0.5| of its check, so "
         "arousal is continuous. Conducive: the table adds 'if a conduciveness "
         "appraisal is accompanied by plans for further action, an ergotropic "
         "shift is to be expected'; the Appraisal has no plan field, so the "
         "step stays down. Obstructive: with `urgency` set the step is scaled by "
         "urgency (0.0-1.0, linear, ASSUMED); unset, the full step applies. "
         "Low urgency has no stated effect in Table 1, so urgency 0 gives "
         "no step. Scherer (1993) Table 2 p. 332 gives the levels: SAD/DEJ "
         "urgency low, DESPAIR urgency high. "
         "Norm met: no step, because the table adds "
         "'elements of pleasantness and high power response', so the net sign "
         "is not fixed. Control steps apply only when `control` is set: "
         "control below 0.5 is 'no or low control'; control above 0.5 with "
         "power (coping_potential) below 0.5 is 'control possible/low power' "
         "(scaled by both distances); control above 0.5 with power at or above "
         "0.5 is balance and adds nothing.",
)

# ---------------------------------------------------------------------------
# The categorical scale, the legacy read-out, and numbers inside functions.
# The value of a function row is its literals other than 0 and 1, in source order.
# ---------------------------------------------------------------------------

register_constant(
    "appraisal._FIELD_CATEGORICAL",
    "9 checks x categorical levels",
    Provenance.CALIBRATED,
    cite="Two-level checks take the poles of [0, 1]. The agency scale is ours: Smith "
         "& Ellsworth (1985) recover self-other responsibility/control and "
         "situational control as two dimensions, not as one scale.",
    note="The three agency levels (self 1.0, other 0.5, circumstance 0.0) are a "
         "judgement: no source ranks the agents by power. potency reads them "
         "through POTENCY_AGENCY_WEIGHT.",
)
register_constant(
    "appraisal._LEGACY_DELTA_SCALE", 0.15, Provenance.CALIBRATED,
    cite="NO SOURCE. No dataset relates Hourglass magnitudes to monoamine "
         "displacement.",
    note="Default of the `scale` parameter of the two legacy delta functions. The "
         "affect core does not read it.",
)
register_constant(
    "appraisal.float_emotion_to_neuro_deltas", (2, 4.0, 4.0), Provenance.CALIBRATED,
    cite="NO SOURCE. 4 is a hand-chosen divisor on two sums of two axes each. 2 "
         "is the stack level of the deprecation warning.",
    note="Deprecated function. float_emotion_to_lovheim_deltas replaces it and "
         "has no such divisor.",
)

_MIDPOINT = "0.5 is the midpoint of the [0, 1] scale of each appraisal check"
_UNKNOWN = (
    "For a check that is centred on 0.5 the default has no effect. Novelty is not "
    "centred: it is copied to unpredictability, which rests at 0.15, so an unset "
    "novelty asserts a half-unexpected event. That is a judgement, and it can "
    "decide the result: an obstructing event with low coping reads as fear with "
    "0.5 and as grief with 0.15. Set novelty when you know it."
)
_RESCALE = "2 maps a half-range of 0.5 onto a full range of 1"

register_constant(
    "appraisal.Appraisal.to_float", (0.5,), Provenance.CALIBRATED,
    cite=_MIDPOINT + ". No source says what an unknown check is worth.",
    note=_UNKNOWN,
)
register_constant(
    "appraisal._FloatAppraisal", (0.5,) * 9, Provenance.CALIBRATED,
    cite=_MIDPOINT + ", the same default as Appraisal.to_float.",
    note=_UNKNOWN,
)
register_constant(
    "appraisal.appraisal_to_float_emotion", (0.5,) * 7, Provenance.STRUCTURAL,
    cite=_MIDPOINT + "; subtracting it centres the check at 0.",
)
register_constant(
    "appraisal.appraisal_to_affect", (2.0,) * 7, Provenance.STRUCTURAL,
    cite=_RESCALE + ": 2x - 1 centres a [0, 1] check on [-1, 1].",
)
register_constant(
    "appraisal._arousal_shift", (2.0,) + (0.5,) * 5, Provenance.STRUCTURAL,
    cite=_MIDPOINT + ". " + _RESCALE + ".",
)
register_constant(
    "appraisal.float_emotion_to_lovheim_deltas", (2.0,) * 3, Provenance.STRUCTURAL,
    cite=_RESCALE + ": a full-corner excursion gives a delta of `scale`.",
)
register_constant(
    "neuro.NeuroState.to_affect", (2.0,), Provenance.STRUCTURAL,
    cite=_RESCALE + ": displacement from BASELINE_LEVEL is in [-0.5, 0.5].",
)
register_constant(
    "neuro.NeuroState.from_affect", (2.0,), Provenance.STRUCTURAL,
    cite=_RESCALE + ", the same factor as NeuroState.to_affect.",
)
register_constant(
    "neuro.NeuroState.__repr__", (1e-9,), Provenance.STRUCTURAL,
    cite="Float tolerance that decides which levels repr() prints.",
)
register_constant(
    "homeostasis.relax", (0.5,), Provenance.STRUCTURAL,
    cite="The definition of a half-life: the gap halves once per half_life.",
)
register_constant(
    "affect.AffectState.blend", (0.5,), Provenance.STRUCTURAL,
    cite="Default weight: equal parts, the same as mixture() without weights.",
)
