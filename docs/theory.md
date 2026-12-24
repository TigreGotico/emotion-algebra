# The model
<!-- agent-hint
covers: why the core has these five coordinates
source: emotion_algebra/affect.py, emotion_algebra/evidence.py, emotion_algebra/prototypes.py
generated: no
verify: python3 -c "import re,subprocess,sys,tempfile,inspect;from emotion_algebra import AffectState;t=open('docs/theory.md').read();assert re.findall(r'(?m)^    (\w+), +# ',t)==list(inspect.signature(AffectState).parameters);p=re.findall(r'\x60{3}python\n(.*?)\x60{3}(?:\n\n\x60{3}text\n(.*?)\x60{3})?',t,re.S);d=tempfile.mkdtemp();sys.exit(not p or any((r:=subprocess.run([sys.executable,'-c',c],cwd=d,capture_output=True,text=True)).returncode or o and r.stdout!=o for c,o in p))"
see: evidence.md
-->

Most emotion libraries pick a theory and implement it. This one implements
several, **grades them by evidence**, and routes every conversion through the one
that actually replicates.

## Why not just use Plutchik and the Hourglass?

Because they do not survive an evidence audit, and their defects are load-bearing.

Ask the Hourglass axes what the average of maximal rage and maximal terror is:

```
(rage + terror) / 2  ==  [0, 0, 0, 0]   ->  neutrality
```
Blend the two most intense negative states a person can have, and get **calm**.

That is not a rounding error. It follows necessarily from putting anger and fear
at opposite ends of one signed axis, and they are **not opposites**. Four
independent research programmes (Smith & Ellsworth 1985, Roseman 1996, Scherer's
SECs, Lerner & Keltner 2001, with *causal mediation*) find that anger and fear
are both unpleasant, both highly aroused, and separated by **control / coping
potential**. They are neighbours.

Two more symptoms of the same mistake:

- The Hourglass's own polarity formula is `(P + |At| − |S| + Ap) / 3`. Those
  absolute values are an **admission**: both poles of Sensitivity are
  unpleasant, so the axis is not hedonically bipolar, which contradicts the
  bipolar geometry the model otherwise assumes.
- A model that puts anger and fear on one axis loses the control dimension, so
  PAD's Dominance cannot be read back from it.

And the audit itself:

| Model | Grade | Why |
|---|---|---|
| Russell's circumplex | `ESTABLISHED` | Best-replicated structure in affective science. Cross-cultural, cross-modal |
| Control separates anger/fear | `ESTABLISHED` | Four programmes converge. Lerner & Keltner show causal mediation |
| No discrete-emotion signatures | `ESTABLISHED` | Lindquist (2012) + Siegel (2018): two meta-analyses, two modalities, same null |
| Fontaine's GRID (4-D) | `SUPPORTED` | Derived from 144 componential features across cultures |
| Valence bipolarity | `CONTESTED` | Happy and sad **co-activate** (Larsen 2001). Unresolved, both readings shipped |
| Lövheim's cube | `SPECULATIVE` | **Never tested empirically.** Its abstract asks for empirical studies |
| Plutchik's antipodal wheel | `METAPHOR` | Smith & Schneider (2009), >2,000 tests: *"no empirical support"* |
| Cambria's Hourglass | `METAPHOR` | Inspired by Plutchik's studies. Built for sentiment engineering |

Ask the library yourself:

```python
from emotion_algebra import evidence
print(evidence.report())
```
## The core

Fontaine, Scherer, Roesch & Ellsworth (2007), *The world of emotions is not
two-dimensional*, derived four dimensions empirically and cross-culturally.
That is the core, with one refinement.

```
AffectState(
    positivity,        # [0, 1]   separable hedonic channels...
    negativity,        # [0, 1]   ...so bittersweet is representable
    potency,           # [-1, 1]  control/coping, THE anger/fear axis
    arousal,           # [0, 1]
    unpredictability,  # [0, 1]
)
```
`valence = positivity − negativity` is available as an exact projection, and
`ambivalence = min(positivity, negativity)` is what a signed axis destroys.

Now the crux case comes out right:

```python
from emotion_algebra import dominant, prototype

anger = prototype("anger")  # negative, aroused, potency +0.60
fear = prototype("fear")    # negative, aroused, potency -0.60
print(dominant(anger.blend(fear, 0.5)))
```

```text
distress
```
## It is not a vector space

There is no `__neg__`, no `__sub__`, no `__mul__`.

Sadness is **not** "minus joy". It has its own action readiness, withdraw,
help-seek, which is not "negative approach". The supported operations are
**convex mixture**, **intensification** (a positive scalar), **decay**
(contraction toward the set point) and **distance**: a convex cone with a metric.

It is not polar or conical either. Plutchik's cone needs a constant-radius circle
to separate quality (angle) from intensity (radius), and the affect circumplex
is an **ellipse**, not a circle (Stanisławski, Cieciuch & Strus 2021). The cone
dies with the wheel.

## Neutrality is not the origin

**"Lack of emotion" is not a state.** Core affect is always on (Barrett &
Bliss-Moreau 2009), you are never without valence and arousal, any more than you
are without a body temperature. The coordinate origin is a *mathematical
reference that nothing occupies.*

What an organism falls toward is a **set point**, and it is not at zero:

- **positivity offset**, at rest, positivity slightly exceeds negativity. This
  is why an organism at rest *explores* instead of freezing.
- **negativity bias**, negativity, once engaged, rises more steeply.
  "Bad is stronger than good" (Baumeister et al. 2001).

```python
from emotion_algebra import ORIGIN, SET_POINT, at_rest

print(at_rest(ORIGIN))     # the origin is not rest
print(at_rest(SET_POINT))  # the set point is
```

```text
False
True
```
Which gives the dynamical system an agent actually needs:

| layer | what it is | timescale |
|---|---|---|
| **emotion** | the current displacement | seconds to minutes |
| **mood** | a slow-moving estimate | hours to days |
| **temperament** | the constitutional set point (the attractor) | stable, per-agent |

**A need deficit is a displacement from the set point**, and the emotion is the
felt signal of it. `drive(state)` returns the restoring vector, the thing a
needs-driven agent minimises:

```python
from emotion_algebra import dominant, prototype, relax

terror = prototype("terror")
print([dominant(relax(terror, dt=dt, half_life=300)) for dt in (0, 150, 300, 900, 3600)])
```

```text
['terror', 'fear', 'apprehension', 'pensiveness', 'acceptance']
```
## Names are a readout, not a basis

Lindquist (2012) and Siegel (2018) find no consistent signature for discrete
emotions. Cowen & Keltner (2017) find categories bridged by **continuous
gradients**. So the honest answer to "what emotion is this?" is a *distribution*:

```python
from emotion_algebra import entropy, label, prototype

mid = prototype("anger").blend(prototype("fear"), 0.5)
print({k: round(v, 2) for k, v in label(mid, top_k=3).items()})
print(round(entropy(mid), 2))  # it sits between names
```

```text
{'distress': 0.49, 'distraction': 0.27, 'annoyance': 0.24}
4.24
```
`dominant()` is the argmax convenience. It throws away the runners-up, which is
where the gradient lives.

## Action readiness tracks potency, not valence

**Anger is negative in valence but approach-motivated** (Carver & Harmon-Jones
2009). That single fact refutes every "negative = avoid" sentiment model.

| | valence | potency | arousal | → |
|---|---|---|---|---|
| anger | − | **+** | high | move *against* |
| fear | − | **−** | high | move *away* |
| sadness | − | − | **low** | *withdraw* |

Valence tells you whether it is good. **Potency tells you what you will do about
it.** Arousal tells you whether you will do it now.

## Neurochemistry, done honestly

Lövheim's error was not "neurochemistry", it was mapping three monoamines onto
eight **emotion names**, a claim nobody knows how to test. Map them to
**computational roles** instead and you stand on replicated ground:

| modulator | role | drives |
|---|---|---|
| dopamine | reward-prediction error, incentive salience, vigor (Schultz 1997) | potency, positivity |
| noradrenaline | arousal. **unexpected** uncertainty (Yu & Dayan 2005) | arousal, unpredictability |
| acetylcholine | **expected** uncertainty. Attentional precision | unpredictability |
| serotonin | patience, inhibition, time-horizon (Doya 2002) | negativity(−), inhibition |
| cortisol | sustained threat under low coping | negativity, potency(−) |
| opioids | hedonic *liking*, the pleasure dopamine is not | positivity |
| testosterone | dominance, status seeking | potency |

Those roles land **directly on the core axes**, because both are describing the
same functional dimensions. A mapping to emotion *names* could never show that.

The payoff, in one test:

```python
from emotion_algebra import NeuroState

# Same threat: equal noradrenaline and cortisol. Only dopamine and testosterone differ.
print(round(NeuroState(noradrenaline=.95, cortisol=.95, dopamine=.15).to_affect().potency, 2))
print(round(NeuroState(noradrenaline=.95, cortisol=.95, dopamine=.85, testosterone=.9).to_affect().potency, 2))
```

```text
-0.77
0.4
```
Lövheim's three monoamines are a **subset** of these, so his cube stays reachable
as a coordinate drop. Nothing downstream breaks.

## Every model converts to every other

The theories are not mutually consistent, so they are not merged. They are
**registered as views on the core**, and conversion is routed through it:

```
   Hourglass ─┐                    ┌─ PAD
   Plutchik ──┼──►  AFFECT CORE  ◄─┼─ circumplex
   Lövheim ───┘                    └─ NeuroState
```
N models, 2N maps, not N². Every pair is reachable, **always**, and every map
says what it costs:

```python
from emotion_algebra import explain_loss, fidelity

print(fidelity("hourglass", "pad"))
print(explain_loss("circumplex", "core"))
```

```text
heuristic
reading from circumplex [lossy]: potency and unpredictability. This is why the circumplex cannot tell anger from fear: they differ on potency, and it has no potency axis. Valence and arousal themselves are carried exactly.
```
**PAD is exact on its own axes.** Pleasure *is* valence, Arousal *is* arousal,
Dominance *is* potency. No fitted weights are necessary, because the core keeps the
control axis.

A conversion that loses information is fine. A conversion that loses it
**silently** is not.

---
[← Quickstart](quickstart.md) · [Home](index.md) · [Evidence →](evidence.md)
