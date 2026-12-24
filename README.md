# emotion-algebra
<!-- agent-hint
covers: what the library does, install, first examples
source: emotion_algebra/__init__.py
generated: no
verify: python3 -c "import re,subprocess,sys,tempfile;p=re.findall(r'\x60{3}python\n(.*?)\x60{3}(?:\n\n\x60{3}text\n(.*?)\x60{3})?',open('README.md').read(),re.S);d=tempfile.mkdtemp();r=subprocess.run([sys.executable,'-c','\nprint(chr(30))\n'.join(c for c,o in p)],cwd=d,capture_output=True,text=True);q=r.stdout.split(chr(30)+'\n');sys.exit(r.returncode or not p or len(q)!=len(p) or any(o and x!=o for (c,o),x in zip(p,q)))"
see: docs/index.md
-->

A Python library for representing, reasoning about, and computing with emotion.
It builds on the parts of affective science that replicate, and it is honest about
the parts that do not.

```python
from emotion_algebra import prototype, dominant

anger = prototype("anger")   # unpleasant, aroused, and IN CONTROL
fear  = prototype("fear")    # unpleasant, aroused, and NOT

print(dominant(anger.blend(fear, 0.5)))
```

```text
distress
```

Most emotion libraries would tell you that blend is **neutrality**: that anger
and fear, being "opposites", cancel out. They do not, and this library does not
say they do. Understanding why is most of what this library is about.

---

## Install

```bash
pip install emotion-algebra
```

| Extra | Adds |
| --- | --- |
| `emotion-algebra[viz]` | plots (matplotlib) |
| `emotion-algebra[neural]` | English text layer (DeepMoji encoder) |
| `emotion-algebra[multilingual]` | experimental Portuguese and Arabic text layer |

`pyproject.toml` names the supported Python versions.

---

## The 60-second version

An emotion is a point in a five-coordinate space:

```python
from emotion_algebra import AffectState

AffectState(
    positivity=0.8,        # how good it feels          [0, 1]
    negativity=0.6,        # how bad it feels           [0, 1]   (yes, both at once)
    potency=0.3,           # how in-control you feel    [-1, 1]
    arousal=0.7,           # how activated you are      [0, 1]
    unpredictability=0.2,  # how unexpected it is       [0, 1]
)
```

Two things about that are unusual, and both are deliberate.

**Positivity and negativity are separate.** People genuinely feel good and bad at
the same time. The classic case is graduation day. A single "valence" number
cannot represent that. Two channels can.

```python
graduation = AffectState(positivity=0.8, negativity=0.6, arousal=0.7)
print(round(graduation.valence, 2))  # "mildly happy", says a one-axis model
print(graduation.ambivalence)        # what the one-axis model destroyed
```

```text
0.2
0.6
```

**Potency is the axis nobody ships.** Anger and fear are both unpleasant and both
highly aroused, so valence and arousal *cannot tell them apart*. What separates
them is your sense of control. Anger is what you feel when something is wrong and
you can act. Fear is what you feel when you can't.

That single axis is why this library exists, and it's the one thing you should
take away.

---

## What you can do with it

### Name a feeling, with honest uncertainty

Emotion names are **labels over regions**, not coordinates. So the answer to
"what emotion is this?" is a distribution, not a word.

```python
from emotion_algebra import prototype, label, dominant, entropy

mixed = prototype("rage").blend(prototype("terror"), 0.5)

print({name: round(p, 2) for name, p in label(mixed, top_k=3).items()})
print(round(entropy(mixed), 2))  # bits: it sits between names, and says so
print(dominant(mixed))           # the convenient answer, which throws the rest away
```

```text
{'distress': 0.49, 'distraction': 0.29, 'apprehension': 0.22}
4.25
distress
```

### Work out what someone will *do*

Motivational direction tracks **potency**, not pleasantness. This is why "negative
= avoid" sentiment systems get anger wrong: anger is unpleasant *and*
approach-motivated.

```python
from emotion_algebra import dominant_tendency

print(dominant_tendency(prototype("anger")))    # move against it
print(dominant_tendency(prototype("fear")))     # move away
print(dominant_tendency(prototype("sadness")))  # give up
print(dominant_tendency(prototype("joy")))      # draw close
```

```text
antagonism
avoidance
withdrawal
affiliation
```

> **Trust the direction. Prefer the distribution.** The signs in the model
> make anger approach while being unpleasant, whatever the size of the guessed
> coefficients. *Which* mode wins the argmax does depend on them. With each
> coefficient changed by up to 50%, `anger → antagonism` holds in **54%** of the runs
> and `fear → avoidance` in **51%**. In most of the other runs `rejection` wins for
> anger and `attending` wins for fear. Use
> `action_readiness()` (the full distribution) when the answer matters, and treat
> `dominant_tendency()` as the convenience it is. See
> [the robustness report](docs/evidence.md#reliability).


### Go from an event to an emotion

Emotions are not triggered by events. They are triggered by your *appraisal* of
events, and the appraisal checks map almost one-to-one onto the core's axes.

```python
from emotion_algebra import Appraisal
from emotion_algebra.appraisal import appraisal_to_affect

# One obstructing event. Vary NOTHING but whether you can cope.
fight  = Appraisal(goal_relevance=0.9, goal_congruence=0.0, coping_potential=0.9)
flight = Appraisal(goal_relevance=0.9, goal_congruence=0.0, coping_potential=0.1)

print(dominant(appraisal_to_affect(fight)))
print(dominant(appraisal_to_affect(flight)))
```

```text
anger
fear
```

Same event. Same unpleasantness. Coping decides whether you fight or flee.

### Build an agent that has moods

Emotion decays toward a **set point**, not toward zero. "No emotion" is not a
state anything is ever in. Resting is a mildly positive, calm, mildly-in-control
place. That is why a creature at rest *explores* rather than freezing.

```python
from emotion_algebra import SET_POINT, at_rest, relax, drive, ORIGIN

print(at_rest(ORIGIN))     # the coordinate origin is NOT rest
print(at_rest(SET_POINT))

# Recovery is a trajectory, not a switch:
terror = prototype("terror")
print(" -> ".join(dominant(relax(terror, dt=dt, half_life=300)) for dt in (0, 150, 300, 900, 3600)))

# What must change to get home again:
print({axis: round(v, 2) for axis, v in drive(terror).items()})
```

```text
False
True
terror -> fear -> apprehension -> pensiveness -> acceptance
{'positivity': 0.2, 'negativity': -0.51, 'potency': 1.05, 'arousal': -0.47, 'unpredictability': -0.75}
```

`drive()` is the restoring force, the thing a needs-driven agent minimizes. **A
need deficit *is* a displacement from the set point**, and the emotion is the felt
signal of it.

### Read the neurochemistry

```python
from emotion_algebra import NeuroState

# Same threat. Only the coping chemistry differs.
afraid = NeuroState(noradrenaline=.95, cortisol=.95, dopamine=.15).to_affect()
able = NeuroState(noradrenaline=.95, cortisol=.95, dopamine=.85, testosterone=.9).to_affect()
for state in (afraid, able):
    print(round(state.potency, 2), dominant_tendency(state))
```

```text
-0.77 avoidance
0.4 approach
```

Neuromodulators are mapped to **computational roles**: dopamine as
reward-prediction error, noradrenaline as unexpected uncertainty, not to emotion
names. That is what makes it testable.

### Convert to whatever your other tools speak

```python
from emotion_algebra import convert, fidelity, explain_loss

print(tuple(round(v, 2) for v in convert(prototype("anger"), "core", "pad")))
print(convert((-0.6, 0.8, 0.6), "pad", "core"))
print(fidelity("hourglass", "pad"))
print(explain_loss("circumplex", "core"))
```

```text
(-0.62, 0.62, 0.6)
AffectState(positivity=0, negativity=0.6, potency=0.6, arousal=0.8, unpredictability=0)
heuristic
reading from circumplex [lossy]: potency and unpredictability. This is why the circumplex cannot tell anger from fear: they differ on potency, and it has no potency axis. Valence and arousal themselves are carried exactly.
```

Every model converts to every other. **Every conversion tells you what it
destroys.** A conversion that loses information is fine. One that loses it
*silently* is not.

---

## The library grades its own claims

This is the feature we're proudest of, and we don't know of another library that
has it.

Affective science does not speak with one voice. Some of the models in here are
replicated across cultures and meta-analyses. One has never been
tested empirically. A library that presents them all in the
same typeface is lying by omission.

So every construct carries a **grade** and its **citation**, in code:

```python
from emotion_algebra import evidence

for key in ("circumplex", "grid", "valence.bipolarity", "lovheim.cube", "plutchik.antipodal"):
    print(key, evidence.grade_of(key))
```

```text
circumplex established
grid supported
valence.bipolarity contested
lovheim.cube speculative
plutchik.antipodal metaphor
```

`evidence.report()` returns the whole table, with citations.

| Grade | Meaning |
| --- | --- |
| `ESTABLISHED` | Replicated, cross-cultural, meta-analytic. Build on it. |
| `SUPPORTED` | Good primary evidence, thin replication. |
| `CONTESTED` | A live scientific conflict. **Both readings are implemented**. |
| `SPECULATIVE` | Proposed, plausible, never tested. Usable, not citable. |
| `METAPHOR` | A design device. Often the most convenient way to *talk* about emotion, which is why it ships. |

If you think a grade is wrong, the citation is right there to argue with.

---

## Is it still an algebra?

Yes, but it is not a vector space.

A vector space with negation says that emotions add, scale, and that every emotion
has an opposite. That claim is false. It gives `(rage + terror)/2 == calm`.

The true structure is:

- **`(S, blend)` is a barycentric algebra**, a convex space. By Stone's theorem
  its models are exactly the convex subsets of vector spaces, so no rigor is
  lost. It just says precisely *which* subset. Closure comes free. Blending never
  needs clamping.
- **`(S, d)` is a metric space.**
- **`{relax_t}` is a contraction semigroup**, so by the Banach fixed-point theorem
  the set point is its **unique** attractor. Every state converges to rest,
  exponentially, from anywhere. That is a theorem, not a preference.

The supported operations are **mixture**, **intensification**, **decay**, and
**distance**. There is no `__neg__`, `__sub__`, `__add__` or `__mul__`, and tests
assert their absence.

**Sadness is not "minus joy."** It has its own pull: withdraw, seek help. That
is not "negative approach."

Full laws, with the ones that *don't* hold: **[docs/core-laws.md](docs/core-laws.md)**

---

## Many models, honestly mapped

This library does not implement *an* emotion model. It implements **several**,
each faithfully, to its own author's specification, grades them by evidence, and
maps between them.

| Model | Author | Grade |
| --- | --- | --- |
| **Affect core** | Fontaine, Scherer, Roesch & Ellsworth (2007) | `SUPPORTED` |
| **Circumplex** | Russell (1980) | `ESTABLISHED` |
| **PAD / VAD** | Mehrabian & Russell (1974) | `SUPPORTED` |
| **Plutchik's wheel** | Plutchik (1980) | `METAPHOR` |
| **Hourglass** | Cambria, Livingstone & Hussain (2012) | `METAPHOR` |
| **Lövheim's cube** | Lövheim (2012) | `SPECULATIVE` |
| **Neuromodulators** | Schultz; Doya; Yu & Dayan | `SUPPORTED` |

So if you came for `joy + trust == love` and `-anger == fear`, they're here, and
they work:

```python
from emotion_algebra.emotions import get_emotion
from emotion_algebra.feelings import get_feeling_from_emotions

anger = get_emotion("anger")
print(anger + 1)
print(-anger)  # Plutchik's "opposite"
print(get_feeling_from_emotions("joy", "trust"))
```

```text
rage
fear
love
```

That arithmetic is correct **for Plutchik's model**. Plutchik's model is not
correct about people. Anger and fear are neighbors, not opposites. Both things
are true, and the library tells you both: the wheel is graded `METAPHOR`, and the
core has no `__neg__`.

**Use the wheel to talk. Use the core to compute.** Convert between them with
a map that says what it costs.

**[docs/models.md](docs/models.md)** has the full catalog.

## Documentation

**New here?** Read them in this order.

| | |
| --- | --- |
| **[Quickstart](docs/quickstart.md)** | Five minutes, hands-on. Start here. |
| **[The model](docs/theory.md)** | Why these axes, and not the others. The science. |
| **[Evidence](docs/evidence.md)** | Every construct, its grade, and its citation. |
| **[Building an agent](docs/agents.md)** | Set points, drives, moods, temperament. The pattern. |
| **[The laws](docs/core-laws.md)** | The algebra, formally, including what it refuses to do. |
| **[Appraisal](docs/appraisal.md)** | From events to emotions. |
| **[Neurochemistry](docs/neurochemistry.md)** | Neuromodulators as computational roles. |
| **[Interop](docs/interop.md)** | PAD, circumplex, and the conversion graph. |
| **[Text & emoji](docs/text_emoji.md)** | Getting emotion out of language. |
| **[The models](docs/models.md)** | Every model, its grade, and how they map. |
| **[CLI](docs/cli.md)** | `emotion-algebra` on the command line. |
| **[API reference](docs/api_reference.md)** | Every public symbol. |

---

## Validation

Each script asks one question and states its own limits. Its output has no result
file in the repository, so this table gives no scores.

| Script in `scripts/validate/` | Question |
| --- | --- |
| `v3_deepmoji_probe.py` | Does DeepMoji, which has no theory of emotion, separate anger from fear, and on which axis? |
| `v5_lerner_keltner.py` | Does the model reproduce the risk judgements of Lerner & Keltner (2001)? It needs no data. |
| `calibrate_prototypes.py` | Which valence and arousal do the human norms of Warriner et al. (2013) give each prototype? |
| `fit_multilingual_probe.py`, `eval_multilingual.py` | Does a probe fitted on English transfer to Portuguese and Arabic? |

`scripts/robustness.py` asks which claims survive a change of the guessed numbers. Its
output is in [the robustness report](docs/evidence.md#reliability).

---

## License

Apache-2.0.
