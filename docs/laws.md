# The laws
<!-- agent-hint
covers: which laws the Hourglass algebra obeys
source: emotion_algebra/plutchik.py, emotion_algebra/distance.py
generated: no
verify: python3 -c 'import re,itertools;import emotion_algebra as m;from emotion_algebra.emotions import EMOTIONS;from emotion_algebra.feelings import FEELINGS;from emotion_algebra.float_emotion import FloatEmotion;t=open("docs/laws.md").read();E=dict(EMOTIONS);S=t.split("\n## ");G=lambda h:[re.split(" {4,}",l.strip())[0].split(" == ") for s in S if s.startswith(h) for b in re.findall("(?ms)^```\n(.*?)^```",s) for l in b.splitlines() if " == " in l];V=list(E.values());Q=lambda l,n:all(eval(x,n)==eval(l[0],n) for x in l[1:]);B=dict(E,neutral=m.Neutrality(),FloatEmotion=FloatEmotion,closest_emotion=m.closest_emotion);U=G("Identity")+G("Negation")+G("Conversion");A=G("Addition");assert len(U)==7 and len(A)==2,(U,A);assert all(Q(l,dict(B,e=e)) for l in U for e in V);assert all(Q(l,dict(B,e=e)) for l in G("Conversion") for e in FEELINGS.values());T=[(a,b,c) for d in {v.dimension.axis for v in V} for a,b,c in itertools.product([v for v in V if v.dimension.axis==d],repeat=3) if max(abs(x.emotional_flow+y.emotional_flow) for x,y in ((a,b),(b,c),(a,c)))<4 and abs(a.emotional_flow+b.emotional_flow+c.emotional_flow)<4];assert len(T)>50 and all(Q(l,dict(a=a,b=b,c=c)) for l in A for a,b,c in T);import subprocess,sys;c,o=re.search("(?ms)^```python\n(.*?)^```\n\n```text\n(.*?)^```",t).groups();assert subprocess.run([sys.executable,"-W","ignore","-c",c],capture_output=True,text=True).stdout==o'
see: cli.md
-->

> **Plutchik / Hourglass model.** This page documents the laws of the
> *Hourglass* algebra, one of the [models](models.md) this library
> implements. For the affect core's laws, see [core-laws](core-laws.md).

emotion-algebra calls itself an algebra, so the laws it obeys are written down
here and **machine-checked** in `test/test_laws.py` with
[hypothesis](https://hypothesis.readthedocs.io/) (deterministic in CI:
`derandomize=True`, 200 examples per law).

Where a law has a boundary, the boundary is part of the law.

## Identity

`Neutrality` is the additive identity.

```
e + neutral == e
neutral + e == e        for every EmotionBase
```
`Neutrality + e` returns a **copy** of `e`, not `e` itself. The named emotions
are shared singletons in the `EMOTIONS` registry, so returning the operand would
expose the registry to mutation through it.

## Negation

Negation is an involution, and opposites are exact negatives.

```
-(-e) == e
e + (-e) == neutral
terror == -rage
amazement == -vigilance
```
That last pair is what makes the Lövheim bridge non-injective, see
[lovheim.md](lovheim.md).

## Addition

Same-axis addition is commutative, and associative **as long as no intermediate
saturates**.

```
a + b == b + a
(a + b) + c == a + (b + c)      only when no partial sum saturates
```
The saturation caveat is load-bearing. Flow is clamped to the hyper range, so
`anger + anger` already saturates, and once an *intermediate* result clamps, the
information needed to re-associate is gone. The property test therefore scopes its
`assume()` to every pairwise partial sum, not only the final one.

Cross-axis `+` and `*` build a `CompositeEmotion`. Both are symmetric, and
`CompositeEmotion` equality is component-set equality (order-independent).

## Subtraction

```
a - b == -(b - a)
```
## Intensity shifts

`<<` and `>>` are inverse shifts along an axis:

```
(a >> n) << n == a      within range
```
## Metric

`emotion_distance` is a true metric on the vector representation:

```
d(a, b) >= 0
d(a, b) == 0   iff  a and b have the same vector
d(a, b) == d(b, a)
d(a, c) <= d(a, b) + d(b, c)
```
## Similarity

`emotion_similarity(a, b)` is in `[0, 1]`, with `1.0` for identical vectors.
Two metrics are offered, `"distance"` (normalized inverse distance, the default)
and `"cosine"`, and an unknown metric raises `ValueError` rather than silently
picking one. A zero vector has no direction, so cosine similarity against it is
defined as `0.5` rather than `NaN`.

**An opposite is not always the least similar thing.** Negation mirrors at the
same intensity tier, so `loathing` (−3) is *further* from `acceptance` (+1) than
`acceptance`'s own opposite `boredom` (−1) is. The law that holds is: the
**extreme of the opposite pole** is least similar *on that axis*.

## Polarity vs valence

These are deliberately different quantities:

* **`valence`** is the Pleasantness axis alone, the hedonic axis.
* **`polarity`** is Cambria's published four-axis formula:

  ```
  polarity = (Pleasantness + |Attention| − |Sensitivity| + Aptitude) / 3
  ```
  on axes normalized to `[−1, 1]`, clamped to `[−1, 1]`.

Sign-flip under negation therefore holds for `polarity` **only on the hedonic
axes**. Because Attention enters as a *magnitude*, both of its poles
(anticipation and surprise) score positive, negating a purely attention-axis
emotion leaves polarity unchanged. That is a consequence of the published
formula, and it is locked by `test_both_attention_poles_score_positive`.

`_circumplex_type` classifies on `polarity`, not `valence`.

## Conversion coherence

Round-tripping through the float space preserves identity:

```
closest_emotion(FloatEmotion.from_emotion(e).as_array) == e
```
for all 24 named emotions and all 40 feelings.

## Lövheim

```
corner.closest_affect()                  names that corner            (bijective)
corner.affect_blend()[its own name]      == 1.0
sum(affect_blend().values())             == 1.0
aptitude(F(p))                           <= 0     for every p in the cube
F is NOT injective                       (a theorem — see lovheim.md)
```
Raising serotonin never moves the result toward a low-serotonin corner
(monotonicity). No symmetry beyond what the paper states is assumed or tested.

## PAD

`from_pad` is a **right inverse of `to_pad` on pleasure and dominance**, to machine
precision, when its solution stays inside the Hourglass bounds. Outside them it
saturates, and does not raise. An example is "maximally pleasant, zero arousal".

Most of the PAD cube is outside. For about 60% of uniform random triples, the round
trip does not give back pleasure and dominance:

```python
import numpy as np
from emotion_algebra.pad import from_pad, to_pad

rng = np.random.default_rng(0)
n = 20000
triples = zip(rng.uniform(-1, 1, n), rng.uniform(0, 1, n), rng.uniform(-1, 1, n))
missed = 0
for p, a, d in triples:
    back = to_pad(from_pad(p, a, d))
    missed += max(abs(back.pleasure - p), abs(back.dominance - d)) > 1e-6
print(round(missed / n, 2))
```

```text
0.6
```

Arousal is the exception by construction: `to_pad` reads it as a *max* over the axes,
and a max is not invertible, so `from_pad` honours it as an activation floor.

## Serialization

Every type round-trips through `to_dict`/`from_dict` and `to_json`/`from_json`
with its type and vector intact, and stateful types (`EmotionalState`,
`EmotionTimeline`) also preserve mood and history. Payloads are stamped
with `schema: 1`. An unknown schema version raises `UnsupportedSchemaError` (a
`ValueError` subclass, so callers that only catch `ValueError` stay safe).

---
[← Emotion algebra](algebra.md) · [Home](index.md) · [CLI reference →](cli.md)
