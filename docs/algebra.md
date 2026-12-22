# Emotion Algebra
<!-- agent-hint
covers: which operators the Hourglass emotions have
source: emotion_algebra/plutchik.py, emotion_algebra/composite_emotions.py
generated: no
verify: python3 -c "import re,subprocess,sys,tempfile;p=re.findall(r'\x60{3}python\n((?:(?!\x60{3}).)*?)\x60{3}\n\n\x60{3}text\n(.*?)\x60{3}',open('docs/algebra.md').read(),re.S);d=tempfile.mkdtemp();sys.exit(not p or any(subprocess.run([sys.executable,'-c',c],cwd=d,capture_output=True,text=True).stdout!=o for c,o in p))"
see: laws.md
-->

> **Plutchik / Hourglass model.** Operator algebra over Cambria's
> four signed axes, one of the [models](models.md) this library
> implements, faithful to the source. See [models](models.md) for how it
> maps onto the others.

All arithmetic operates on the signed integer axis of the Hourglass model.
Each emotion occupies one of 24 named lattice points across four axes.

## Intensity arithmetic

Moving along an axis upgrades or downgrades intensity:

```
annoyance (+1) → anger (+2) → rage (+3) → mega rage (offset 1) → hyper rage (offset ≥3)
```
| Operator | Example | Result |
|----------|---------|--------|
| `+ int` | `annoyance + 1` | `anger` |
| `- int` | `anger - 1` | `annoyance` |
| `+ int` past ±3 | `rage + 1` | `mega rage` |
| `/ int` | `rage / 3` | `annoyance` |
| `// int` | `rage // 2` | `annoyance` |
| `<< int` | `anger << 1` | `annoyance` |
| `>> int` | `annoyance >> 1` | `anger` |

## Negation, opposite pole

`-emotion` flips the sign on the same axis, returning the symmetric opposite:

| Expression | Result | Axis |
|------------|--------|------|
| `-anger` | `fear` | Sensitivity |
| `-joy` | `sadness` | Pleasantness |
| `-trust` | `disgust` | Aptitude |
| `-rage` | `terror` | Sensitivity |
| `-ecstasy` | `grief` | Pleasantness |

## Same-axis addition

Two emotions on the same axis sum their flows:

```python
from emotion_algebra import get_emotion

annoyance, anger, joy, serenity = (get_emotion(n) for n in ["annoyance", "anger", "joy", "serenity"])
print(annoyance + annoyance)  # flow 1+1 = 2
print(anger + anger)          # flow 2+2 = 4
print(joy + serenity)         # flow 2+1 = 3
```

```text
anger
mega rage
ecstasy
```
## Cross-axis composition

Two emotions on **different** axes produce a `CompositeEmotion`:

```python
from emotion_algebra import get_emotion

joy, trust = get_emotion("joy"), get_emotion("trust")
composite = joy + trust   # spans Pleasantness and Aptitude
print(type(composite).__name__)
print(composite.name)
print(composite.valence, composite.arousal, composite.type)
```

```text
CompositeEmotion
pleasantness of joy, aptitude of trust
2 2 excited positive
```
The result is always a `CompositeEmotion`. Its name describes its components, not the dyad. To get the named `Feeling`, use `get_feeling("love")`, see [Feelings](feelings.md).

## `*` operator

`emotion1 * emotion2` (different axes) is an alias for cross-axis `+` and
returns `CompositeEmotion`.

## Comparison

All comparison operators compare `emotional_flow` values:

```python
from emotion_algebra import get_emotion

rage, anger, annoyance, fear, apprehension = (
    get_emotion(n) for n in ["rage", "anger", "annoyance", "fear", "apprehension"])
print(rage > anger, anger > annoyance, fear < apprehension)
```

```text
True True True
```
Comparing emotions from different axes is numerically valid but
psychologically meaningless, use with care.

## Hyper-intensity

Flows beyond ±3 generate hyper-emotions with an `intensity_offset`:

| `intensity_offset` | Prefix |
|--------------------|--------|
| 1 | `mega` |
| 2 | `extreme` |
| ≥3 | `hyper` |

```python
from emotion_algebra import get_emotion

rage = get_emotion("rage")
for n in (1, 2, 3):
    print(rage + n)
```

```text
mega rage
extreme rage
hyper rage
```
An in-range arithmetic result (e.g. `annoyance + 1 == anger`, `|flow| <= 3`)
always carries `intensity_offset == 0`, only flow magnitudes beyond 3 are
"hyper".

## `<<` / `>>` are exact inverses

Both operators accept an `int` or another same-dimension `Emotion`:

```python
from emotion_algebra import get_emotion

anger, annoyance = get_emotion("anger"), get_emotion("annoyance")
print((anger >> annoyance) << annoyance == anger)
```

```text
True
```
`>>` raises intensity (`self.flow + other.flow`). `<<` lowers it
(`self.flow - other.flow`), the same convention for both `int` and
`Emotion` operands.

## Composite-emotion arithmetic returns typed results

Every operator on `CompositeEmotion` returns another member of the algebra
(`Emotion`, `CompositeEmotion`, `FloatEmotion`, or `Neutrality`), never a
bare `numpy.ndarray`. In particular `CompositeEmotion * Emotion` computes the
2×2 matrix product of the two `as_matrix` representations and projects the
flattened result back into a `FloatEmotion` via
`FloatEmotion.from_embedding`, rather than returning the raw matrix.
```
---
[← Feelings](feelings.md) · [Home](index.md) · [Hourglass laws →](laws.md)
