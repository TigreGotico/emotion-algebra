# Emotion Taxonomy
<!-- agent-hint
covers: which emotions exist and which names collide
source: emotion_algebra/emotions.py, emotion_algebra/taxonomy.py
generated: no
verify: python3 -c "import re,subprocess,sys,tempfile;p=re.findall(r'\x60{3}python\n((?:(?!\x60{3}).)*?)\x60{3}\n\n\x60{3}text\n(.*?)\x60{3}',open('docs/taxonomy.md').read(),re.S);d=tempfile.mkdtemp();sys.exit(not p or any(subprocess.run([sys.executable,'-c',c],cwd=d,capture_output=True,text=True).stdout!=o for c,o in p))"
see: feelings.md
-->

> **Plutchik / Hourglass model.** The 24 named emotions and their axes,
> as Plutchik and Cambria define them. One of the [models](models.md)
> this library implements.

The Hourglass of Emotions (Cambria et al. 2012) defines four axes, each with
three intensity levels per polarity (±1, ±2, ±3).

## Axes and emotions

| Axis | flow +3 | +2 | +1 | −1 | −2 | −3 |
|------|---------|----|----|----|----|----|
| **Pleasantness** | ecstasy | joy | serenity | pensiveness | sadness | grief |
| **Attention** | vigilance | anticipation | interest | distraction | surprise | amazement |
| **Sensitivity** | rage | anger | annoyance | apprehension | fear | terror |
| **Aptitude** | admiration | trust | acceptance | boredom | disgust | loathing |

Positive pole = approach / active / desirable.
Negative pole = avoidance / suppressed / aversive.

**Sensitivity axis direction**: anger (+) is an approach response (high reactivity,
outward activation). Fear (−) is an avoidance response (defensive, inward).
Per Öhman (1986), this is not a hedonic distinction, both poles are arousal states.

## Intensity levels

| `|flow|` | Level | Example |
|-----------|-------|---------|
| 1 | basic (primary) | annoyance, apprehension |
| 2 | mild (secondary) | anger, fear |
| 3 | intense (tertiary) | rage, terror |
| 0 | neutral | Neutrality |

## All 24 named emotions

```
Pleasantness: ecstasy, joy, serenity, pensiveness, sadness, grief
Attention:    vigilance, anticipation, interest, distraction, surprise, amazement
Sensitivity:  rage, anger, annoyance, apprehension, fear, terror
Aptitude:     admiration, trust, acceptance, boredom, disgust, loathing
```
## Accessing emotions

```python
from emotion_algebra.emotions import NEGATIVE_EMOTIONS, POSITIVE_EMOTIONS

# Only Pleasantness-axis emotions are in these lists.
print([e.name for e in POSITIVE_EMOTIONS])
print([e.name for e in NEGATIVE_EMOTIONS])
```

```text
['serenity', 'joy', 'ecstasy']
['pensiveness', 'sadness', 'grief']
```
## Two lineages, one name

Ten names are claimed by **both** dyad lineages, and they mean different things:

* a **Feeling** is a Plutchik dyad, two *primaries* combined.
* a **CompositeEmotion** is an Hourglass compound, the same pairing at maximum
  intensity.

So `love` is `joy + trust` as a Feeling but `ecstasy + admiration` as a
CompositeEmotion: the same dyad, a very different intensity.

| Name | Feeling (Plutchik dyad) | CompositeEmotion (Hourglass compound) |
|---|---|---|
| aggressiveness | anger + anticipation | rage + vigilance |
| anxiety | anticipation + fear | terror + vigilance |
| awe | fear + surprise | terror + amazement |
| contempt | disgust + anger | rage + loathing |
| disapproval | surprise + sadness | grief + amazement |
| envy | sadness + anger | grief + admiration |
| love | joy + trust | ecstasy + admiration |
| optimism | anticipation + joy | ecstasy + vigilance |
| remorse | sadness + disgust | grief + loathing |
| submission | trust + fear | terror + admiration |

### Resolving a name

`emotion_algebra.taxonomy` is the single sanctioned lookup. It **prefers the
Feeling** by default, the lower-intensity reading is the one a plain English
name usually means, and the preference is explicit rather than a side-effect of
import order:

```python
from emotion_algebra import describe_collision, is_ambiguous, resolve

print(type(resolve("love")).__name__)
print(type(resolve("love", prefer="composite")).__name__)
print(is_ambiguous("love"), is_ambiguous("joy"))
print(describe_collision("love"))
```

```text
Feeling
CompositeEmotion
True False
{'name': 'love', 'feeling': ['joy', 'trust'], 'composite': ['ecstasy', 'admiration']}
```
An unknown name returns `None`. An unknown `prefer` raises `ValueError`. Every
collision's resolution is locked by a test, so the answer cannot drift.

---
[← The models](models.md) · [Home](index.md) · [Feelings →](feelings.md)
