# Appraisal
<!-- agent-hint
covers: how an appraisal becomes an emotion
source: emotion_algebra/appraisal.py
generated: no
verify: python3 -c "import re,subprocess,sys,tempfile;p=re.findall(r'\x60{3}python\n((?:(?!\x60{3}).)*?)\x60{3}\n\n\x60{3}text\n(.*?)\x60{3}',open('docs/appraisal.md').read(),re.S);d=tempfile.mkdtemp();sys.exit(not p or any(subprocess.run([sys.executable,'-c',c],cwd=d,capture_output=True,text=True).stdout!=o for c,o in p))"
see: neurochemistry.md
-->

`emotion_algebra.appraisal` implements Scherer's Component Process Model, the
idea that an emotion is not triggered by an event but by an organism's
**appraisal** of it, along a fixed sequence of Stimulus Evaluation Checks (SECs).

Scherer, K. R. (2001), *Appraisal considered as a process of multilevel sequential
checking*, in Scherer, Schorr & Johnstone (eds), Appraisal Processes in Emotion,
OUP, 92-120.

```python
from emotion_algebra import Appraisal, appraisal_to_emotion

fight = Appraisal(goal_relevance="relevant", goal_congruence="incongruent",
                  agency="other", coping_potential="high")
flight = Appraisal(goal_relevance="relevant", goal_congruence="incongruent",
                   agency="other", coping_potential="low")

print(appraisal_to_emotion(fight).name)
print(appraisal_to_emotion(flight).name)
```

```text
anger
fear
```
The *same* obstructing event yields anger or fear depending on nothing but
whether the organism believes it can cope. That flip is the model's whole point.

## The checks

`Appraisal` takes a category or a number from 0 to 1 for each field:

| Field | Values | Meaning |
|---|---|---|
| `novelty` | `expected` / `unexpected` | how unexpected the event is |
| `goal_relevance` | `relevant` / `irrelevant` | does it matter to an active goal |
| `goal_congruence` | `congruent` / `incongruent` | does it help or obstruct the goal |
| `agency` | `self` / `other` / `circumstance` | who caused it |
| `coping_potential` | `high` / `low` | can I act on it |
| `intrinsic_pleasantness` | `pleasant` / `unpleasant` | is the thing itself pleasant |
| `norm_compatibility` | `compatible` / `incompatible` | does it fit norms |
| `control` | `high` / `low` | can anyone control it (arousal only) |
| `urgency` | `high` / `low` | how urgently the event demands a reaction (arousal only) |

`Agency` is a `StrEnum`, so it compares equal to its string value and serializes
cleanly, `agency=Agency.OTHER` and `agency="other"` are interchangeable.

## Two mappings

`appraisal_to_emotion` is the **discrete** mapping: a rule table, first match
wins, `Neutrality` when nothing matches. It returns one of the 24 named emotions.

`appraisal_to_float_emotion` is the **continuous** mapping: it scores all four
Hourglass axes rather than snapping to a name, so it can express partial and
blended appraisals.

```python
from emotion_algebra import Appraisal, appraisal_to_float_emotion

for coping in ("high", "low"):
    a = Appraisal(goal_relevance="relevant", goal_congruence="incongruent",
                  agency="other", coping_potential=coping)
    print(appraisal_to_float_emotion(a).as_array)  # sensitivity, attention, pleasantness, aptitude
```

```text
[ 0.25  0.2  -0.35  0.1 ]
[-0.75  0.2  -0.35 -0.4 ]
```
Note the continuous map produces *mild* magnitudes here, so these vectors are smaller than the named emotions of the discrete map. The axis sign, which is what carries the fight-or-flight
distinction, flips exactly as the theory requires. If you want a name, use the
discrete map. If you want a vector to do arithmetic on, use the continuous one.

## Where the coefficients are

`APPRAISAL_COEFFS` holds the weights of the Hourglass mapping. The mapping to the
affect core has its own module constants in `emotion_algebra/appraisal.py`, such as
`POTENCY_COPING_WEIGHT` and `AROUSAL_STEPS`. A few numbers are literals inside a
function. One is the 0.5 that stands for a check that you leave unset.

Each of these numbers has a row in `emotion_algebra/provenance.py`. The row gives the
source, or says that the number is a judgement:

```python
from emotion_algebra import provenance

for key in ("POTENCY_COPING_WEIGHT", "Appraisal.to_float"):
    row = provenance.of(f"appraisal.{key}")
    print(key, row.value, row.provenance)
```

```text
POTENCY_COPING_WEIGHT 0.75 calibrated
Appraisal.to_float (0.5,) calibrated
```

Set `novelty` when you know it. It goes directly to `unpredictability`, so an unset
novelty asserts a half-unexpected event, and that can decide the name:

```python
from emotion_algebra import Appraisal, appraisal_to_affect, dominant

for novelty in (None, 0.15):
    a = Appraisal(goal_relevance=0.9, goal_congruence=0.0, coping_potential=0.1, novelty=novelty)
    print(novelty, dominant(appraisal_to_affect(a)))
```

```text
None fear
0.15 grief
```

## Threat responds even when coping is neutral

`appraisal_to_float_emotion` computes Sensitivity, the axis from fear (negative) to
anger (positive), as:

```
sensitivity = obstruction · (coping_potential − 0.5) · sensitivity_coping_gain
            − obstruction · sensitivity_threat_floor
```
The first term is zero at *neutral* coping: 0.5, or unset. Without the second term, a
fully obstructed goal then gives no fear and no anger. The threat floor closes that
gap. It moves each value toward fear, and coping still decides the sign at the ends:

```python
from emotion_algebra import Appraisal
from emotion_algebra.appraisal import APPRAISAL_COEFFS, appraisal_to_float_emotion

shipped = APPRAISAL_COEFFS["sensitivity_threat_floor"]
for floor in (0.0, shipped):
    APPRAISAL_COEFFS["sensitivity_threat_floor"] = floor
    print(floor, [
        appraisal_to_float_emotion(
            Appraisal(goal_relevance=1.0, goal_congruence=0.0, coping_potential=coping)
        ).sensitivity
        for coping in (0.0, 0.5, 1.0)
    ])
```

```text
0.0 [-0.5, 0.0, 0.5]
0.5 [-0.75, -0.25, 0.25]
```

## Appraisal is the core, one layer up

Two of the core's axes **are** appraisal checks. This is not a fit. It is an
identity, and it is the strongest argument for these axes over any others.

| core axis | appraisal check |
| --- | --- |
| `potency` | **coping potential**, centred and signed |
| `unpredictability` | **novelty** |
| `positivity`/`negativity` | goal congruence, tempered by intrinsic pleasantness |
| `arousal` | CPM checks, each step scaled by distance from neutral: unpleasant, obstructive, incompatible norms, and control with low power raise it; pleasant, conducive and no or low control lower it. Control steps need `control` set. `urgency` scales the obstructive step in proportion; unset, the full step applies |

```python
from emotion_algebra import Appraisal, appraisal_to_affect, dominant

# One obstructing event. Change only whether you can cope with it.
for coping in (0.9, 0.1):
    a = Appraisal(goal_relevance=0.9, goal_congruence=0.0, coping_potential=coping)
    print(dominant(appraisal_to_affect(a)))
```

```text
anger
fear
```
The dimensions of felt emotion turn out to be the dimensions of appraisal, because appraisal is what constructs the feeling.

## Straight through to neurochemistry

```python
from emotion_algebra import Appraisal, NeuroState, appraisal_to_affect

flight = Appraisal(goal_relevance=0.9, goal_congruence=0.0, coping_potential=0.1)
n = NeuroState.from_affect(appraisal_to_affect(flight))
print(round(n.cortisol, 2), round(n.dopamine, 2))  # baseline is 0.5
```

```text
0.87 0.33
```
The agent loop, end to end:

```
needs -> appraisal -> affect core -> (tendency, drive) -> behaviour
                          |
                          +-> neuromodulators (learning rates, exploration)
```
See [neurochemistry](neurochemistry.md) and [building an agent](agents.md).

## The other mappings

`appraisal_to_emotion` (discrete, categorical) and `appraisal_to_float_emotion`
(continuous, Hourglass axes) map the same appraisal onto the Plutchik and
Hourglass [models](models.md). `appraisal_to_affect` maps it onto the core.

`float_emotion_to_neuro_deltas()` is **deprecated**, it returns non-negative
deltas, while its replacement returns *signed* ones, so it is not a drop-in
substitution. Migrate deliberately.

---
[← Core laws](core-laws.md) · [Home](index.md) · [Neurochemistry →](neurochemistry.md)
