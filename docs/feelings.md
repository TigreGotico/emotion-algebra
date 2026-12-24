# Feelings
<!-- agent-hint
covers: how to get a named dyad
source: emotion_algebra/feelings.py
generated: no
verify: python3 -c "import re,subprocess,sys,tempfile;p=re.findall(r'\x60{3}python\n((?:(?!\x60{3}).)*?)\x60{3}\n\n\x60{3}text\n(.*?)\x60{3}',open('docs/feelings.md').read(),re.S);d=tempfile.mkdtemp();sys.exit(not p or any(subprocess.run([sys.executable,'-c',c],cwd=d,capture_output=True,text=True).stdout!=o for c,o in p))"
see: algebra.md
-->

> **Plutchik model.** The named dyads, as Plutchik defines them. One of
> the [models](models.md) this library implements.

A `Feeling` is a **named cultural label** for a multi-axis emotional state, Plutchik's primary dyads and extensions.

## Feeling vs CompositeEmotion

| | `CompositeEmotion` | `Feeling` |
|-|--------------------|-----------|
| Created by | `emotion1 + emotion2` (cross-axis) | `Feeling("love")` or `get_feeling()` |
| Type | algebraic representation | psychological/cultural label |
| Named dyad lookup | `COMPOSITE_EMOTIONS_NAMES` | `FEELING_NAMES` |
| Inherits | `Emotion` (operator algebra) | standalone |

The `+` operator always returns `CompositeEmotion`.  `Feeling` is constructed
explicitly.

## Named dyads (selection)

Each dyad below names a specific pair of adjacent emotions. The list is a selection, not the full set.

| Components | Feeling name |
|------------|-------------|
| `joy + trust` | love |
| `joy + surprise` | delight |
| `anticipation + trust` | hope |
| `fear + sadness` | despair |
| `anticipation + joy` | optimism |
| `sadness + disgust` | remorse |
| `trust + fear` | submission |
| `anticipation + fear` | anxiety |

Full list: `FEELING_NAMES` in `emotion_algebra/feelings.py`.

## Creating a Feeling

```python
from emotion_algebra import get_feeling

love = get_feeling("love")
print(love.name, love.valence, love.arousal, love.type)
```

```text
love 2 2 excited positive
```
## Feeling properties

Each `Feeling` exposes the same core properties as an `Emotion`, computed from its component emotions.

| Property | Definition |
|----------|-----------|
| `valence` | sum of `e.valence` for all component emotions (Pleasantness contributions only) |
| `arousal` | `max(e.arousal)` across components |
| `type` | Russell Circumplex classification using `valence` and `arousal` |
| `emotional_flow` | sum of all component flows (signed net activation) |
| `emotion_vector` | 4-element list `[sensitivity, attention, pleasantness, aptitude]` |

## Opposite feelings

`OPPOSITE_FEELINGS_NAMES` maps each feeling to its psychological opposite:

```python
from emotion_algebra.feelings import OPPOSITE_FEELINGS_NAMES

print(OPPOSITE_FEELINGS_NAMES["love"])
print(OPPOSITE_FEELINGS_NAMES["optimism"])
```

```text
remorse
disapproval
```
---
[← Emotion taxonomy](taxonomy.md) · [Home](index.md) · [Emotion algebra →](algebra.md)
