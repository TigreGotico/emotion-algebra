# Building an agent that feels
<!-- agent-hint
covers: how to run an emotional state over time
source: emotion_algebra/homeostasis.py, emotion_algebra/tendency.py, emotion_algebra/appraisal.py
generated: no
verify: python3 -c "import re,subprocess,sys,tempfile;p=re.findall(r'\x60{3}python\n(.*?)\x60{3}(?:\n\n\x60{3}text\n(.*?)\x60{3})?',open('docs/agents.md').read(),re.S);d=tempfile.mkdtemp();sys.exit(not p or any((r:=subprocess.run([sys.executable,'-c',c],cwd=d,capture_output=True,text=True)).returncode or o and r.stdout!=o for c,o in p))"
see: state.md
-->

This is the page for anyone making something that has to have an emotional life
over time, a game NPC, a conversational agent, a companion, a simulation.

The short version: **an emotion is a displacement, and a need is the force that
caused it.**

---

## Rest is not zero

Start here, because everything else depends on it.

"No emotion" is not a state anything is ever in. Core affect is always on, you
are never without valence and arousal, any more than you are without a body
temperature. So the coordinate origin is a *mathematical reference that nothing
occupies*.

What an organism actually falls toward is a **set point**, and it is **not** at
zero:

```python
from emotion_algebra import ORIGIN, SET_POINT, at_rest

print(at_rest(ORIGIN))
print(at_rest(SET_POINT))
print(SET_POINT.valence.__round__(2), SET_POINT.potency, SET_POINT.arousal)
```

```text
False
True
0.15 0.15 0.2
```
Rest is *mildly pleasant*. That's the **positivity offset**, and it is why a
creature at rest **explores** instead of freezing. An agent that decays to zero
is an agent that becomes inert. An agent that decays to the set point is one that
gets curious again.

## The three timescales

| layer | what it is | timescale |
| --- | --- | --- |
| **emotion** | the current displacement | seconds to minutes |
| **mood** | a slow-moving estimate of where you've been | hours to days |
| **temperament** | the constitutional set point, the attractor | stable, per-agent |

Emotion relaxes toward mood. Mood drifts toward temperament. This is Mehrabian's
distinction, made mechanical.

## Emotion decays home, not to nothing

```python
from emotion_algebra import dominant, drive_magnitude, prototype, relax

terror = prototype("terror")

for dt in (0, 150, 300, 900, 3600):
    s = relax(terror, dt=dt, half_life=300)
    print(dt, dominant(s), round(drive_magnitude(s), 2))
```

```text
0 terror 1.48
150 fear 1.05
300 apprehension 0.74
900 pensiveness 0.18
3600 acceptance 0.0
```
That is a **recovery trajectory**, not a switch. The agent passes down through
fear and apprehension on its way back from terror, gets quietly pensive, and
finally settles.

This is a theorem, not a heuristic: relaxation is a **contraction semigroup**, so
by the Banach fixed-point theorem the set point is its **unique** attractor and
*every* state converges to it, exponentially, from anywhere. See
[the laws](core-laws.md).

## Needs are displacements

Here is the pattern.

**A need deficit *is* a displacement from the set point**, and the emotion is the
felt signal of that displacement. So `drive()`, the vector pointing home, is
exactly the quantity a needs-driven agent minimises.

```python
from emotion_algebra import drive, drive_magnitude, prototype

for axis, value in drive(prototype("terror")).items():
    print(f"{axis:17} {value:+.2f}")
print(round(drive_magnitude(prototype("terror")), 2))  # total unmet demand
```

```text
positivity        +0.20
negativity        -0.51
potency           +1.05
arousal           -0.47
unpredictability  -0.75
1.48
```
Read that as a to-do list. A terrified agent's single loudest need is **to regain
control**, and an agent that knows this can *act on it*, which an agent holding
only "negative, aroused" cannot.

### The loop

```python
from emotion_algebra import (
    BASELINE_TEMPERAMENT, Appraisal, appraisal_to_affect, dominant_tendency,
    drive, relax,
)

class Agent:
    def __init__(self, temperament=BASELINE_TEMPERAMENT):
        self.temperament = temperament
        self.state = temperament.set_point

    def tick(self, dt):
        """Time passes. Feelings fade toward rest."""
        self.state = relax(self.state, dt=dt, temperament=self.temperament)

    def perceive(self, event: Appraisal, weight=0.5):
        """Appraise an event and let it move the state."""
        self.state = self.state.blend(appraisal_to_affect(event), weight)

    def act(self):
        return dominant_tendency(self.state)

    def wants(self):
        return drive(self.state, self.temperament.set_point)

agent = Agent()
agent.perceive(Appraisal(goal_relevance=0.9, goal_congruence=0.0, coping_potential=0.1), weight=0.9)
print(agent.act())
agent.tick(3600)
print(agent.act())
```

```text
avoidance
rest
```
That's the whole architecture:

```
event -> appraisal -> affect -> (tendency, drive) -> behaviour
                        ^                              |
                        +------- relax toward rest ----+
```
## Temperament: why two agents differ

Two agents in identical circumstances feel differently because they fall toward
different points. That is what "disposition" means, mechanically.

```python
from emotion_algebra import AffectState, Temperament

cheerful = Temperament(
    set_point=AffectState(positivity=0.35, negativity=0.02, potency=0.30, arousal=0.25),
    resilience=180.0,  # half-life in seconds
)
anxious = Temperament(
    set_point=AffectState(positivity=0.10, negativity=0.15, potency=-0.20,
                          arousal=0.35, unpredictability=0.40),
    resilience=900.0,
    negativity_bias=2.0,  # bad news counts double
)
```
Pass the temperament to `relax` and `perturb`. `relax` falls toward
`temperament.set_point` and halves the gap every `temperament.resilience`
seconds. `perturb` multiplies a push on negativity by
`temperament.negativity_bias`.

```python
from emotion_algebra import AffectState, Temperament, perturb

cheerful = Temperament(set_point=AffectState(positivity=0.35, negativity=0.02), resilience=180.0)
anxious = Temperament(set_point=AffectState(positivity=0.10, negativity=0.15),
                      resilience=900.0, negativity_bias=2.0)

bad_news = {"negativity": 0.2}
cheerful_hit = perturb(cheerful.set_point, bad_news, temperament=cheerful)
anxious_hit = perturb(anxious.set_point, bad_news, temperament=anxious)

print(round(cheerful_hit.negativity - cheerful.set_point.negativity, 2))
print(round(anxious_hit.negativity - anxious.set_point.negativity, 2))
```

```text
0.3
0.4
```
The same bad news lands harder on the anxious agent, and it takes five times as
long to come back (900 s against 180 s). An anxious agent also rests at *lower
control* and *higher expected surprise*. You did not script any of that. It
follows from the temperament.

## Bad news lands harder than good news

```python
from emotion_algebra import SET_POINT, perturb

print(round(perturb(SET_POINT, {"positivity": 0.3}).positivity - SET_POINT.positivity, 2))
print(round(perturb(SET_POINT, {"negativity": 0.3}).negativity - SET_POINT.negativity, 2))
```

```text
0.3
0.45
```
The **negativity bias**, equal pushes, unequal landings. One insult outweighs one
compliment, and your agent should behave the same way, because people do.

## Reading the agent's chemistry

If your architecture wants a neuromodulator layer (for drives, learning rates,
exploration/exploitation), it's right there:

```python
from emotion_algebra import NeuroState, prototype

n = NeuroState.from_affect(prototype("terror"))
print(round(n.dopamine, 2), round(n.noradrenaline, 2), round(n.cortisol, 2))
```

```text
0.14 0.62 0.82
```
Modulators map to **computational roles**, dopamine as reward-prediction error,
noradrenaline as unexpected uncertainty, serotonin as patience and time-horizon.
Those roles are directly useful to a learning agent. See
[neurochemistry](neurochemistry.md).

## Practical notes

**Pick a half-life that matches your tick rate.** `resilience` is in seconds. A
game running at 60 fps and a chat agent replying every 30 seconds want very
different numbers.

**Blend, don't add.** `state.blend(felt, weight)` is how an event moves an agent.
There is no `+`, and there is no `-`. Weight is "how much did this land", in
`[0, 1]`.

**Use the distribution, not just the name.** `label(state)` gives you the full
picture and `entropy(state)` tells you when the agent is genuinely conflicted, which is often the most interesting thing to render.

**Ambivalence is a feature.** An agent can be genuinely happy *and* sad at once
(`positivity` and `negativity` are separate channels). That's the bittersweet
ending, the reluctant victory, the goodbye, and a signed-valence model cannot
represent any of them.

---

## Where next

- Why the axes are what they are → **[the model](theory.md)**
- The formal guarantees (including Banach) → **[the laws](core-laws.md)**
- Turning events into emotions → **[appraisal](appraisal.md)**

---
[← Evidence](evidence.md) · [Home](index.md) · [State & timeline →](state.md)
