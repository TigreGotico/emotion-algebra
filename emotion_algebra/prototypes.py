"""Named emotions as regions of the affect core.

These are **prototypes, not basis vectors**.  Lindquist et al. (2012) and Siegel
et al. (2018) — two meta-analyses, neuroimaging and autonomic — find no
consistent, category-specific signature for discrete emotions.  So an emotion
name is a *label applied to a region*, and the honest readout is a distribution
over labels (:mod:`emotion_algebra.readout`), never an assignment to one.

Cowen & Keltner (2017) found the same shape from the other direction: many
distinguishable categories, but bridged by *continuous gradients* rather than
separated by sharp boundaries.  Prototypes-plus-gradients is exactly that.

Coordinate provenance is **mixed, and the mix matters** — see :data:`PROTOTYPES`.
Valence and arousal are taken from human norms; potency and unpredictability are
reasoned from the appraisal literature, which measures a different construct.

The families, as the appraisal literature describes them:

* **anger family** — negative, high arousal, **high coping**, low
  unpredictability.  You know what happened and you can act on it.
* **fear family** — negative, high arousal, **low coping**, **high
  unpredictability**.  You don't and you can't.  (Smith & Ellsworth 1985;
  Lerner & Keltner 2001.)
* **sadness family** — negative, low coping, and *certain*.  The loss is already
  suffered; nothing is to be done.
* **surprise family** — **unpredictability dominant**, valence near zero.
"""
from __future__ import annotations

from typing import Dict

from emotion_algebra.affect import AffectState

#: Named emotion prototypes in core coordinates.
#:
#: The 24 Plutchik names are kept because they are a useful, widely-understood
#: vocabulary — but here they are *labels over regions*, not axes.
#:
#: **Provenance differs by axis, and that matters.**
#:
#: * ``positivity``/``negativity`` and ``arousal`` are **taken directly from human
#:   norms** — Warriner, Kuperman & Brysbaert (2013), *Norms of valence, arousal
#:   and dominance for 13,915 English lemmas*, Behav. Res. Methods 45:1191-1207,
#:   rescaled from their 1-9 scale.
#:
#:   Because they are *taken from* Warriner, correlating them *against* Warriner
#:   is circular and proves nothing.  Any honest evaluation of these coordinates
#:   must use held-out data.
#: * ``potency`` and ``unpredictability`` are **reasoned from the appraisal
#:   literature**, because Warriner does not measure them.  ``unpredictability``
#:   has no counterpart there at all, and ``potency`` — see below — is a
#:   *different construct* from Warriner's "dominance".
#:
#: Potency is appraised coping, not felt dominance
#: -----------------------------------------------
#: Potency and Warriner's dominance are related, but the differences look
#: systematic: humans rate ``rage`` as *less* dominant than
#: ``anger`` (losing your temper is losing control), while the appraisal
#: literature has rage as the *higher*-coping state.
#:
#: .. warning::
#:    **PROVISIONAL.**  No result file is in the repository.  The comparison
#:    rests on the prototype names that appear in Warriner — a small sample, and
#:    one where some entries need hand-picked substitutes for word-sense
#:    confounds (Warriner's ``ecstasy`` is the *drug*).
#:    The direction of the finding is stable; the magnitude is not established.
#:    Do not cite it.
#:
#: These are two different things, and conflating them is a mistake the field
#: makes:
#:
#: * **appraised coping potential** (the *antecedent*): "can I do something about
#:   this?"  Anger is caused by a HIGH-coping appraisal; fear by a LOW-coping one.
#:   This is what Smith & Ellsworth (1985) and Lerner & Keltner (2001) measured,
#:   and it is what ``potency`` means here.
#: * **felt dominance** (the *consequent*): how in-control you feel while in the
#:   grip of the state.  Anger scores only moderately — being enraged is not
#:   being in control.  This is what Warriner's raters reported.
#:
#: They correlate, but they are not the same axis.  ``potency`` is the first.
#: The ordering the appraisal literature predicts — anger above fear — holds in
#: the human data too (anger +0.03 vs fear -0.42 on Warriner's scale), which is
#: the claim that matters; the absolute magnitudes are not transferable.
PROTOTYPES: Dict[str, AffectState] = {
    # --- joy family ---
    "serenity":     AffectState(positivity=0.69, potency=0.25, arousal=0.24, unpredictability=0.05),
    "joy":          AffectState(positivity=0.80, potency=0.35, arousal=0.57, unpredictability=0.10),
    # Warriner's "ecstasy" is dominated by the DRUG sense; the substitute
    # "ecstatic" is used. Note the human norms put it BELOW joy on valence
    # (0.36 vs 0.80) — Plutchik's intensity ladder (serenity < joy < ecstasy)
    # does not hold in ratings data. The data wins.
    "ecstasy":      AffectState(positivity=0.36, potency=0.45, arousal=0.74, unpredictability=0.15),

    # --- sadness family: negative, LOW arousal, low potency ---
    # Warriner has no "pensiveness"; the substitute "pensive" is used.
    "pensiveness":  AffectState(negativity=0.30, potency=-0.20, arousal=0.18, unpredictability=0.10),
    "sadness":      AffectState(negativity=0.65, potency=-0.35, arousal=0.23, unpredictability=0.15),
    "grief":        AffectState(negativity=0.67, potency=-0.55, arousal=0.49, unpredictability=0.20),

    # --- anger family: negative, high arousal, HIGH appraised coping, certain ---
    "annoyance":    AffectState(negativity=0.51, potency=0.30, arousal=0.39, unpredictability=0.15),
    "anger":        AffectState(negativity=0.62, potency=0.60, arousal=0.62, unpredictability=0.15),
    "rage":         AffectState(negativity=0.62, potency=0.80, arousal=0.70, unpredictability=0.10),

    # --- fear family: negative, high arousal, LOW coping, HIGH uncertainty ---
    "apprehension": AffectState(negativity=0.21, potency=-0.30, arousal=0.40, unpredictability=0.45),
    "fear":         AffectState(negativity=0.52, potency=-0.60, arousal=0.64, unpredictability=0.70),
    "terror":       AffectState(negativity=0.56, potency=-0.90, arousal=0.67, unpredictability=0.90),

    # --- trust family ---
    "acceptance":   AffectState(positivity=0.46, potency=0.20, arousal=0.41, unpredictability=0.10),
    "trust":        AffectState(positivity=0.56, potency=0.30, arousal=0.41, unpredictability=0.10),
    "admiration":   AffectState(positivity=0.65, potency=0.35, arousal=0.56, unpredictability=0.15),

    # --- disgust family: rejecting; disgust is potent (it expels) ---
    "boredom":      AffectState(negativity=0.56, potency=0.10, arousal=0.20, unpredictability=0.05),
    "disgust":      AffectState(negativity=0.42, potency=0.35, arousal=0.50, unpredictability=0.15),
    "loathing":     AffectState(negativity=0.65, potency=0.50, arousal=0.44, unpredictability=0.15),

    # --- anticipation family: engaged, forward-leaning ---
    "interest":     AffectState(positivity=0.42, potency=0.25, arousal=0.42, unpredictability=0.30),
    "anticipation": AffectState(positivity=0.06, potency=0.35, arousal=0.55, unpredictability=0.35),
    "vigilance":    AffectState(positivity=0.17, potency=0.45, arousal=0.33, unpredictability=0.35),

    # --- surprise family: unpredictability dominant ---
    "distraction":  AffectState(negativity=0.24, potency=-0.05, arousal=0.37, unpredictability=0.55),
    "surprise":     AffectState(positivity=0.61, potency=-0.15, arousal=0.70, unpredictability=0.85),
    # "amazement" is not in Warriner; "amazed" is.
    "amazement":    AffectState(positivity=0.64, potency=-0.20, arousal=0.62, unpredictability=1.00),

    # --- states the Plutchik lexicon has no word for, but the space needs ---
    #: The midpoint of rage and terror: negative, with coping cancelled out —
    #: which is what the Hourglass axes wrongly called "neutrality".
    #: valence/arousal from Warriner.
    "distress":     AffectState(negativity=0.44, potency=-0.05, arousal=0.38, unpredictability=0.50),
    #: Negative, low coping, self-directed — the state Tomkins has and Plutchik
    #: does not.
    "shame":        AffectState(negativity=0.59, potency=-0.65, arousal=0.55, unpredictability=0.15),
}


def prototype(name: str) -> AffectState:
    """Return the core prototype for *name*.

    *name* may be in any supported language: ``anger``, ``raiva`` and ``غضب``
    all return the same state, because they are three names for one point in the
    core rather than three points. That the point is the *same* one is an
    assumption, not a finding — see :mod:`emotion_algebra.names`.

    Raises
    ------
    KeyError
        If *name* is not a known prototype in any language.
    """
    from emotion_algebra.names import canonical

    key = canonical(name)
    if key is None or key not in PROTOTYPES:
        raise KeyError(f"unknown emotion prototype: {name!r}")
    return PROTOTYPES[key]
