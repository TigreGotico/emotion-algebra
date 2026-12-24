# State & Timeline
<!-- agent-hint
covers: how to accumulate Hourglass emotions over time
source: emotion_algebra/state.py
generated: no
verify: python3 -c "import re,subprocess,sys,tempfile;p=re.findall(r'\x60{3}python\n((?:(?!\x60{3}).)*?)\x60{3}\n\n\x60{3}text\n(.*?)\x60{3}',open('docs/state.md').read(),re.S);d=tempfile.mkdtemp();sys.exit(not p or any(subprocess.run([sys.executable,'-c',c],cwd=d,capture_output=True,text=True).stdout!=o for c,o in p))"
see: core-laws.md
-->

> **Plutchik / Hourglass model.** Stateful accumulation over the Hourglass
> axes. For the affect core's dynamics, set points, drives, temperament,
> see [building an agent](agents.md).

## EmotionalState

`EmotionalState` (`state.py:EmotionalState`) is a mutable 4-axis float accumulator representing an agent's running affective state. Each call to `apply()` adds a weighted emotion vector to the running total, and `decay()` fades that total toward zero over time.

```python
from emotion_algebra import EmotionalState, get_emotion

state = EmotionalState()
state.apply(get_emotion("joy"), weight=0.8)
state.apply(get_emotion("fear"), weight=0.3)
state.decay(factor=0.9)  # fade all axes by 10%
print(state.valence(), state.arousal())
print(state.snapshot())  # sensitivity, attention, pleasantness, aptitude
```

```text
1.4400000000000002 1.4400000000000002
[-0.54  0.    1.44  0.  ]
```
### apply / decay / reset

- `apply(emotion, weight=1.0)`: adds `weight * emotion.as_array` to the internal vector. Returns `self` for chaining.
- `decay(factor=0.9)`: multiplies all axes by `factor`. This simulates emotional fading over time.
- `reset()`: zeroes all axes.

### Serialization

A state serializes to a plain dictionary, so you can persist it as JSON and restore it later.

```python
from emotion_algebra import EmotionalState, get_emotion

state = EmotionalState()
state.apply(get_emotion("joy"))
print(EmotionalState.from_dict(state.to_dict()) == state)
```

```text
True
```
### Arithmetic

States support vector arithmetic directly, so you can combine or scale two running states without unpacking their axes by hand.

```python
from emotion_algebra import EmotionalState, get_emotion

a, b = EmotionalState(), EmotionalState()
a.apply(get_emotion("joy"))
b.apply(get_emotion("fear"))
print((a + b).snapshot())
print((a * 0.5).snapshot())
print(a == b)
```

```text
[-2.  0.  2.  0.]
[0. 0. 1. 0.]
False
```
## EmotionTimeline

`EmotionTimeline` (`state.py:EmotionTimeline`) records a sequence of `EmotionalState` snapshots, enabling temporal analysis. Append a snapshot after each event, and the timeline tracks how the state moves over the whole sequence.

```python
from emotion_algebra import EmotionalState, EmotionTimeline, get_emotion

state, timeline = EmotionalState(), EmotionTimeline()
for name in ["joy", "fear", "joy"]:
    state.apply(get_emotion(name))
    state.decay(0.85)
    timeline.append(state)

print(timeline.drift())              # last snapshot minus first
print(timeline.dominant_sequence())  # one entry for each snapshot
```

```text
[-1.445    0.       1.22825  0.     ]
[EmotionObject:joy, FeelingObject:guilt, FeelingObject:guilt]
```
### Use cases

| Goal | Method |
|------|--------|
| Track mood shift over a conversation | `append()` after each turn, then inspect `drift()` |
| Find the most frequent dominant emotion | `Counter(timeline.dominant_sequence())` |
| Persist state across sessions | `timeline.to_dict()` then JSON then `from_dict()` |

## Core states do not fit

`EmotionalState.apply` takes the four-axis emotion types. An `AffectState`, such as the result of `affect_from_text`, has five coordinates, and `apply` raises `ValueError` for it. To move a core state over time, use `AffectState.blend` and `relax`, see [building an agent](agents.md).

---
[← Building an agent](agents.md) · [Home](index.md) · [The laws →](core-laws.md)
