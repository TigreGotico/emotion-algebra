# Evidence
<!-- agent-hint
covers: the grade of each construct, the source of each number, and which claims survive a change of the guesses
source: emotion_algebra/evidence.py, emotion_algebra/provenance.py, scripts/robustness.py
generated: no
verify: python3 -c "import re,subprocess,sys,tempfile;p=re.findall(r'\x60{3}python\n(.*?)\x60{3}(?:\n\n\x60{3}text\n(.*?)\x60{3})?',open('docs/evidence.md').read(),re.S);d=tempfile.mkdtemp();r=subprocess.run([sys.executable,'-c','\nprint(chr(30))\n'.join(c for c,o in p)],cwd=d,capture_output=True,text=True);q=r.stdout.split(chr(30)+'\n');sys.exit(r.returncode or not p or len(q)!=len(p) or any(o and x!=o for (c,o),x in zip(p,q)))" && python3 -m pytest -q test/test_provenance.py test/test_robustness.py -k docs
see: theory.md
-->

Affective science does not speak with one voice. Some of the models in this
library are replicated across cultures and meta-analyses. One has never been
tested empirically. **A library that presents them all in the same typeface is lying
by omission.**

So every construct carries a machine-readable grade and its citation:

```python
from emotion_algebra import evidence

print(evidence.grade_of("circumplex"))
print(evidence.grade_of("lovheim.cube"))
print(evidence.get("lovheim.cube").citable)
```

```text
established
speculative
False
```

`evidence.report()` returns the whole table, with citations.

## The grades

| Grade | Meaning |
| --- | --- |
| `ESTABLISHED` | Replicated, cross-cultural, and/or meta-analytic. Safe to build on. |
| `SUPPORTED` | Good primary evidence, but thin or same-group replication. |
| `CONTESTED` | A live scientific conflict. **Both readings are implemented**. The library does not pick a winner. |
| `SPECULATIVE` | Proposed, plausible, never empirically tested. Usable, but it may not be cited as evidence for anything. |
| `METAPHOR` | A design device. Either empirically disconfirmed, or never intended as an empirical claim. Often still the most convenient way to *talk* about emotion, which is why it ships. |

A grade is **not** a judgement of usefulness. Plutchik's wheel is graded
`METAPHOR` and is extremely useful, as a vocabulary. The grade says what the
evidence supports, not what the construct is good for.

`ESTABLISHED` and `SUPPORTED` are `CITABLE`. The rest are not.

## What holds up

**`ESTABLISHED`**

- **The circumplex** (Russell 1980, Watson & Tellegen 1985). Valence × arousal is
  the best-replicated structure in affective science. It recurs across
  self-report, similarity ratings, languages and cultures.
- **Control separates anger from fear** (Smith & Ellsworth 1985, Roseman 1996,
  Scherer's SECs, Lerner & Keltner 2001). Four independent programmes converge.
  Lerner & Keltner show control *mediates* the divergent risk judgements. That is
  causal, not correlational.
- **Discrete emotions have no consistent signature** (Lindquist et al. 2012,
  Siegel et al. 2018). Two meta-analyses, different modalities (neuroimaging, autonomic physiology), the same null. This is why emotion names are a **readout**
  in this library, never a basis.
- **Dopamine encodes reward-prediction error** (Schultz, Dayan & Montague 1997).
  Note it tracks *wanting*, not *liking*. Conflating the two is the classic error.
- **Noradrenaline signals arousal and unexpected uncertainty** (Aston-Jones &
  Cohen 2005, Yu & Dayan 2005).

**`SUPPORTED`**

- **The GRID four dimensions** (Fontaine, Scherer, Roesch & Ellsworth 2007), valence, potency, arousal, unpredictability, from 144 componential features
  across cultures. A 2-D solution was statistically insufficient. Partially
  self-replicated by the same group. No fully independent replication located,
  hence `SUPPORTED` rather than `ESTABLISHED`.
- **Action readiness** (Frijda 1986, Frijda, Kuipers & ter Schure 1989), and it is
  *predicted by* appraisal, which is why this library derives it rather than
  treating it as an independent axis.
- **Anger is approach-motivated** despite negative valence (Carver & Harmon-Jones
  2009). This breaks any model tying approach to positive valence.
- **Serotonin, acetylcholine, cortisol** in their computational roles (Doya 2002,
  Yu & Dayan 2005).
- **PAD's dominance**, weak psychometrics as a general third factor, but it earns
  its keep precisely where valence and arousal fail: anger vs fear.

## What is genuinely unresolved

**`CONTESTED`, and both readings ship.**

- **Is valence bipolar?** Russell says yes. Cacioppo & Berntson's evaluative space
  model says positivity and negativity are separable systems that can co-activate, and Larsen, McGraw & Cacioppo (2001) show happiness and sadness *do* co-activate
  in predictably ambivalent situations (graduation day). On an average day, affect
  behaves bipolarly. **Unresolved.** So the core carries separable
  `positivity`/`negativity` channels *and* exposes signed `valence` as their
  difference. You get both.
- **Panksepp's primary-process systems**, real causal manipulation (stimulation,
  lesion, pharmacology), but almost entirely in animals. The leap to "the signature
  of a named human emotion" is exactly what Barrett disputes.
- **Oxytocin and affiliation**, Kosfeld et al. (2005) show it increases trust. De
  Dreu et al. (2010) show it can raise out-group derogation. It is **not** a
  "niceness" dial, and modelling it as one would misread the evidence.

## What does not hold up

**`SPECULATIVE`**

- **Lövheim's cube.** **Never empirically tested**, no study has measured monoamine
  levels against discrete emotion reports in the same subjects. The abstract
  itself says that "further empirical studies are needed to establish its validity".
  For scale, the far narrower serotonin-*depression*
  hypothesis did not survive umbrella review (Moncrieff et al. 2022), and a
  3-monoamine → 8-discrete-emotion mapping is a much stronger claim on far less
  evidence.

  It ships because downstream consumers use it and because the cube is a useful
  labelling convention. **It is not a model of neurochemistry.** For a defensible
  one, see [neurochemistry](neurochemistry.md).

**`METAPHOR`**

- **Plutchik's antipodal wheel.** Smith & Schneider (2009) ran over 2,000
  statistical tests and report the emotion-wheel theory *"receives no empirical
  support"*. The opposite-pairs structure is borrowed from the colour wheel, and
  its flagship pair is refuted directly: anger and fear are **neighbours**, both
  negative and high-arousal, differing on control.
- **Plutchik's cone.** It needs a constant-radius circle to separate quality
  (angle) from intensity (radius). The affect circumplex is an **ellipse**
  (Stanisławski, Cieciuch & Strus 2021), so the decomposition does not hold. This
  is why the library does not use a polar or conical geometry.
- **Cambria's Hourglass.** Self-described as "primarily inspired by Plutchik's studies on
  human emotions", constructed to compute a polarity score for sentiment analysis. No
  factor-analytic derivation from ratings data. And its own polarity formula takes
  the **absolute value** of Attention and Sensitivity, a formal admission that
  those axes are not hedonically bipolar, which contradicts the bipolar geometry
  the model otherwise assumes. Excellent engineering. Not a finding.

## Provisional findings

Some things this library has measured but does not consider established. They are
marked in the code, and they should not be cited.

**Appraised coping is not felt dominance** (`PROVISIONAL`). Our `potency` axis
means *appraised coping potential*, "can I act on this?", the antecedent
judgement that Smith & Ellsworth and Lerner & Keltner measured. PAD's *dominance*
means how in-control you feel *while in the grip* of the state. The two are related, but the differences look systematic: humans rate `rage` as *less*
dominant than `anger` (being enraged is not being in control), while the appraisal
literature has rage as the *higher*-coping state.

The direction is stable. The magnitude is not established. The comparison needs
hand-picked substitutes for some terms, because of word-sense confounds (Warriner's
*ecstasy* is the drug). No result file is in the repository. **Do not cite it.**

## Arguing with a grade

Every grade carries its citation. If you think one is wrong, the source is right
there:

```python
from emotion_algebra import evidence

print(evidence.get("plutchik.antipodal").cite)
print(evidence.get("plutchik.antipodal").note)
```
Open an issue. This is the part of the library most worth being wrong about in
public.


---

# Where the numbers came from

The grades above cover the **theories**. They say nothing about the fact that
`NEGATIVITY_BIAS = 1.5` was chosen by hand.

So every constant in the library carries its own provenance:

```python
from emotion_algebra import provenance

print(provenance.of("homeostasis.NEGATIVITY_BIAS").provenance)
print(provenance.counts())
```

```text
calibrated
{'fitted': 4, 'published': 0, 'calibrated': 33, 'structural': 9, 'assumed': 0}
```

`provenance.report()` returns the full audit.

| Provenance | Meaning | Count |
| --- | --- | --- |
| `FITTED` | Derived from a dataset. The record names the script that did it, except for `neural.PROBE`: its script is not in the repository | **4** |
| `PUBLISHED` | Copied verbatim from a named table | **0** |
| `CALIBRATED` | A judgement call, with a stated rationale | **33** |
| `STRUCTURAL` | Fixed by definition: a midpoint, a unit conversion, a print tolerance | **9** |
| `ASSUMED` | A bare number with no reason, **every one is a bug** | **0** |

**33 of 46 registered constants are guesses.** Tests check the register in both
directions:

- In `homeostasis`, `tendency`, `appraisal`, `neuro` and `affect`, every number
  needs a row. This includes private constants and numbers inside functions. Inside
  a function or a class body, 0, 1 and subscripts are exempt.

- In the rest of the package, every public module-level number needs a row, or a
  place on the list of structural names in `test/test_provenance.py`.

- Every row must name a constant that exists, and the recorded number must equal
  the live number. For a function, the row records its literals in source order,
  without 0 and 1. The `neural.SATURATION_CAPS` row records only two of the literals
  in its function. A table that a row describes in words has no number to compare.

To add a constant, call `register_constant` for it in `emotion_algebra/provenance.py`.
Then run `python scripts/robustness.py` and paste its output into the report below. A
test fails while the pasted report is not equal to a run.

## Why they are not fitted

Because the data is not obtainable, and we will not fabricate it:

- **GRID per-emotion coordinates**, Fontaine et al. (2007) state in their own
  footnote 3 that the numbers are *not published in the article* and "can be
  requested from the first author". No open repository has them. Eyeballing their
  Figure 1 would be fabrication.
- **Smith & Ellsworth (1985)** appraisal table, **Frijda et al. (1989)**
  action-readiness table, paywalled, 403 everywhere.

## One constant whose usual citation is wrong

`NEGATIVITY_BIAS = 1.5` is easy to justify by pointing at "bad is stronger than
good" (Baumeister et al. 2001). **That paper is a narrative review and reports no
ratio.** The familiar "bad counts about twice as much" is Kahneman & Tversky's
loss-aversion λ ≈ 2.25, fitted to **monetary gambles**, a different domain, and
never established for affective weighting.

The direction is well-evidenced. The magnitude is ours. The library says so.

<a name="reliability"></a>
# Robustness, which claims survive if the guesses are wrong?

You cannot validate a constant you have no data for. You **can** measure which of
your conclusions depend on it.

`scripts/robustness.py` scales each guessed constant that a claim depends on by its own
random factor within ±50% (1000 runs, seed 0). Then it evaluates each claim again.
`UNREAD` in the script lists the 18 guessed constants that no claim depends on, and
the reason for each.

| Verdict | Meaning |
| --- | --- |
| `EARNED` | Some sizes of the constants break the claim. At least 90% of the draws do not. |
| `by construction` | The run cannot test the claim. |
| `fragile` | 50% to 90% of the draws keep the claim. |
| `NOT EARNED` | Fewer than 50% of the draws keep the claim. |

A share is an estimate. The range after it is its sampling error: the Wilson
interval at two standard errors. When the 90% or the 50% limit is inside the range,
the claim gets the verdicts on both sides, because another seed can put it on the
other side.

`EARNED` means that a claim holds when our guesses change. It does not mean that it
is a finding about people. Do not cite it as one.

```
  coping chemistry flips anger and fear under identical threat   97.7% ( 96.5% to  98.5%)  EARNED
  sadness -> withdrawal                                          96.3% ( 94.9% to  97.3%)  EARNED
  grief -> withdrawal                                            90.8% ( 88.8% to  92.5%)  EARNED or fragile (90% limit is within the sampling error)
  at the set point, nothing is demanded (rest)                   89.1% ( 87.0% to  90.9%)  EARNED or fragile (90% limit is within the sampling error)
  surprise -> attending                                          85.9% ( 83.6% to  88.0%)  fragile
  shame -> withdrawal                                            73.7% ( 70.8% to  76.4%)  fragile
  joy -> affiliation                                             64.1% ( 61.0% to  67.1%)  fragile
  disgust -> rejection                                           54.8% ( 51.6% to  57.9%)  fragile
  anger -> antagonism                                            54.2% ( 51.0% to  57.3%)  fragile
  fear -> avoidance                                              51.0% ( 47.8% to  54.2%)  fragile or NOT EARNED (50% limit is within the sampling error)
  anger and fear separate on potency                            100.0% ( 99.6% to 100.0%)  by construction
  valence/arousal CANNOT separate anger from fear               100.0% ( 99.6% to 100.0%)  by construction
  rage + terror -> distress, not neutrality                     100.0% ( 99.6% to 100.0%)  by construction
  anger approaches while being unpleasant                       100.0% ( 99.6% to 100.0%)  by construction
  coping alone flips anger and fear                             100.0% ( 99.6% to 100.0%)  by construction
  L&K: anger judges risk lower than fear                        100.0% ( 99.6% to 100.0%)  by construction
  L&K: anger patterns with happiness, not fear                  100.0% ( 99.6% to 100.0%)  by construction
  rest is NOT the origin                                        100.0% ( 99.6% to 100.0%)  by construction
  rest is mildly positive (the positivity offset)               100.0% ( 99.6% to 100.0%)  by construction
  every state relaxes home                                      100.0% ( 99.6% to 100.0%)  by construction
  every prototype names itself                                  100.0% ( 99.6% to 100.0%)  by construction
  bad news lands harder than good (negativity bias)              83.5% ( 81.0% to  85.7%)  by construction
```

## What this means

**Twelve claims are true by construction**, for three different reasons. Their share
is not evidence for them.

- **Signs or structure decide seven of them.** No size of a guessed constant can break
  these: anger and fear separate on potency, anger approaches, coping flips anger and
  fear, the two Lerner & Keltner claims, the return to rest, and the prototype names.
  The support for the signs is the literature that fixed them: Smith & Ellsworth
  (1985), Lerner & Keltner (2001), and Carver & Harmon-Jones (2009).

- **Two read fitted coordinates only**, and the run does not change those: valence and
  arousal cannot separate anger from fear, and rage + terror gives distress.

- **Three read back constants that we chose**: rest is not the origin, rest is mildly
  positive, and bad news lands harder than good. A large enough change does break
  these.

The script prints the reason for each:

```
  - anger and fear separate on potency: reads back the signs given to the two prototypes; scaling keeps a sign
  - valence/arousal CANNOT separate anger from fear: reads fitted coordinates only, and the run does not perturb those
  - rage + terror -> distress, not neutrality: valence and arousal of the blend come from fitted coordinates only
  - anger approaches while being unpleasant: avoidance is a product with max(0, -potency), so it is 0 for anger
  - coping alone flips anger and fear: potency has the sign of (coping - 0.5) for any positive weight
  - L&K: anger judges risk lower than fear: the anger input has more coping and less novelty; risk is monotone in both
  - L&K: anger patterns with happiness, not fear: the inputs of anger and happiness are closer on coping and equal on novelty
  - rest is NOT the origin: reads back SET_POINT and REST_TOLERANCE
  - rest is mildly positive (the positivity offset): reads back the positivity and negativity of SET_POINT
  - every state relaxes home: exponential decay reaches its target for any half-life, given enough time
  - every prototype names itself: the nearest prototype to a prototype is itself, at distance 0
  - bad news lands harder than good (negativity bias): reads back NEGATIVITY_BIAS, which was chosen above 1
```

**Two claims are earned.** The first is that coping chemistry flips anger and fear
under the same threat. Both sides have noradrenaline 0.95 and cortisol 0.95. Only
dopamine and testosterone differ. The second is that sadness leads to withdrawal. We
tuned the coefficients until the prototypes gave the modes that the literature
describes, so this label is not an independent result.

**Three claims have a limit inside their range.** For seeds 0 to 4, `grief → withdrawal`
gives 88.7% to 90.8%, and "at the set point, nothing is demanded" gives 86.4% to 89.1%.
`fear → avoidance` gives 49.6% to 52.3%. Do not rely on them. A claim near a limit can
be marked with one seed and not with another. Its range shows how near it is.

**The negativity bias is true by construction.** The claim tests only that
`NEGATIVITY_BIAS` is above 1, and we chose 1.5. Its 83.5% shows how often a 50% change
to 1.5 stays above 1. The direction has a source. The size does not.

**Most action-readiness labels are fragile.** `anger → antagonism` holds in 54.2% of
the draws. In most of the others `rejection` wins. `fear → avoidance` holds in 51.0%,
and in the others `attending` wins. Which mode wins depends on coefficients that nobody
has fitted. Approach never wins over antagonism, because `HOSTILE_APPROACH_SHARE` stays
below 1. Prefer `action_readiness()`, the full distribution, over `dominant_tendency()`.

# Open gaps

These gaps are open:

- **Potency and unpredictability are not fitted.** Pending the GRID data.
- **The text layer is English. Portuguese and Arabic are experimental.** Every
  dataset behind it (DeepMoji, GoEmotions, EmoBank, Warriner) is English. The
  *core*, appraisal → affect → tendency, is language-agnostic. The text layer is
  not. It does not detect the language: it reads a text as English unless you pass
  `lang`. A `lang` code with no evaluated encoder is
  [refused](text_emoji.md#the-language-boundary).

  Where a probe fitted on English is applied zero-shot, the crux test asks two
  things: do anger and fear separate, and do they separate on **potency**? The
  verdicts are:

  | lang | separating axis | verdict |
  |---|---|---|
  | pt | potency | transfers |
  | ar | **unpredictability** | **partial** |

  `scripts/validate/eval_multilingual.py` measures the effect sizes, and
  `evidence.get("text.multilingual_transfer").note` records them. **The
  anger/fear-on-potency claim is NOT established for Arabic.**
- **The prototypes are not checked in another language.** No human-rated Arabic norms
  with valence, arousal and dominance were located. ANLAW (Azar & Sorace, AMLaP 2021)
  rates 422 Lebanese Arabic words on valence and arousal only. The Arabic entries in
  the widely-used NRC lexicon family are *machine translations* of English scores, so
  they are not used here. For European Portuguese, Soares et al. (2012,
  [DOI 10.3758/s13428-011-0131-7](https://doi.org/10.3758/s13428-011-0131-7)) rate 1,034
  words on all three, but the prototypes are not yet compared with them. So
  `prototypes.cross_lingual_transfer` is graded `CONTESTED`: GRID supports the four
  *dimensions* replicating across cultures, but not the *per-term positions*.
- **The distance metric is unvalidated.** No Euclidean-vs-angular comparison
  against human similarity judgements exists here. Russell's (1980) similarity
  matrix was not obtainable.
- **Ambivalence is representable but never validated** against human mixed-emotion
  reports.

---
[← The model](theory.md) · [Home](index.md) · [Building an agent →](agents.md)
