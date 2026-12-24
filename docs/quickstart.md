# Quickstart
<!-- agent-hint
covers: a first use of the library
source: emotion_algebra/__init__.py
generated: no
verify: python3 -c "import re,subprocess,sys,tempfile;p=re.findall(r'\x60{3}python\n(.*?)\x60{3}(?:\n\n\x60{3}text\n(.*?)\x60{3})?',open('docs/quickstart.md').read(),re.S);d=tempfile.mkdtemp();subprocess.run([sys.executable,'-c','import emotion_algebra as e;e.affect_from_text(chr(97))'],cwd=d,capture_output=True);r=subprocess.run([sys.executable,'-c','\nprint(chr(30))\n'.join(c for c,o in p)],cwd=d,capture_output=True,text=True);q=r.stdout.split(chr(30)+'\n');sys.exit(r.returncode or not p or len(q)!=len(p) or any(o and x!=o for (c,o),x in zip(p,q)))"
see: theory.md
-->

Five minutes. By the end you'll be able to read an emotion out of text, work out
what someone will *do* about it, and give an agent a mood that persists.

```bash
pip install emotion-algebra
```
---

## 1. An emotion is a point, not a word

```python
from emotion_algebra import prototype

anger = prototype("anger")
fear  = prototype("fear")

for state in (anger, fear):
    print(round(state.valence, 2), state.arousal, state.potency)
```

```text
-0.62 0.62 0.6
-0.52 0.64 -0.6
```
Look carefully. Anger and fear have **nearly the same valence** and **nearly the
same arousal**. They differ almost entirely on `potency`, the sense of being able
to act.

This is why "negative sentiment, high arousal" is not a useful answer: it is true
of both, and they need opposite responses.

## 2. Blend them, and get something real

```python
from emotion_algebra import dominant

print(dominant(anger.blend(fear, 0.5)))
```

```text
distress
```
Unpleasant, activated, with the sense of control cancelled out. (Libraries that
treat anger and fear as opposites return **neutrality** here, they average to
zero. Blend maximal rage with maximal terror and get *calm*.)

`blend` is a **convex mixture**: `a.blend(b, w)` is `(1-w)·a + w·b`, and it can
never leave the space. There is no `+`, no `-`, and no unary minus. See
[the laws](core-laws.md) for why.

## 3. Names are distributions, not labels

Emotion names are regions, not coordinates, so the honest answer is a
distribution:

```python
from emotion_algebra import label, entropy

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
High entropy is not a failure to classify. It is the state genuinely being between
categories, which is a real thing for a state to do.

## 4. Work out what they'll do

Motivational direction tracks **potency**, not pleasantness:

```python
from emotion_algebra import dominant_tendency

print(dominant_tendency(prototype("anger")))    # move against it
print(dominant_tendency(prototype("fear")))     # move away
print(dominant_tendency(prototype("sadness")))  # give up
print(dominant_tendency(prototype("disgust")))  # push it away
print(dominant_tendency(prototype("joy")))      # draw close
```

```text
antagonism
avoidance
withdrawal
rejection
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
> [the reliability report](evidence.md#reliability).


Anger is **unpleasant and approach-motivated**, which breaks every "negative =
avoid" model. Sadness and fear are both unpleasant and both low-control. What
separates them is *certainty*. Fear is an uncertain threat you can't handle, so
you run. Grief is a certain loss you can't handle, so you stop.

## 5. Read emotion out of text

```bash
pip install "emotion-algebra[neural]"
```

This step needs the `neural` extra. It downloads the DeepMoji model on first use. The text
is read as English unless you pass `lang`.

```python
from emotion_algebra import affect_from_texts, dominant

angry, afraid = affect_from_texts([
    "This is the third time your app has lost my work. Fix it.",
    "I don't know if I'm doing this right and I'm scared I've broken something.",
])

for state in (angry, afraid):
    print(round(state.valence, 2), round(state.potency, 2), dominant(state))
```

```text
-0.43 0.16 disgust
-0.47 -0.42 apprehension
```
Near-identical valence. **Opposite potency.** One will escalate. One will quietly
disappear.

> **Emoji tell you how
> someone feels. Punctuation tells you how loudly**, the probe reads emoji *and*
> typographic cues (`!!!`, CAPS, `sooo`), because emphasis is what carries
> arousal. See [text & emoji](text_emoji.md).

## 6. Go from an event to an emotion

Emotions aren't caused by events. They're caused by your **appraisal** of events.

```python
from emotion_algebra import Appraisal, dominant
from emotion_algebra.appraisal import appraisal_to_affect

# One obstructing event. Vary NOTHING but whether you can cope with it.
fight  = Appraisal(goal_relevance=0.9, goal_congruence=0.0, coping_potential=0.9)
flight = Appraisal(goal_relevance=0.9, goal_congruence=0.0, coping_potential=0.1)

print(dominant(appraisal_to_affect(fight)))
print(dominant(appraisal_to_affect(flight)))
```

```text
anger
fear
```
Two of the core's axes *are* appraisal checks, `potency` **is** coping potential,
`unpredictability` **is** novelty, so most of that mapping is an identity, not a
fit. See [appraisal](appraisal.md).

## 7. Give an agent a mood

Emotion decays toward a **set point**, not toward zero. "No emotion" is not a
state anything is ever in.

```python
from emotion_algebra import SET_POINT, ORIGIN, at_rest, relax, drive

print(at_rest(ORIGIN))     # the coordinate origin is NOT rest
print(at_rest(SET_POINT))  # rest is mildly positive, calm, mildly in control

# Recovery is a trajectory:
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
`drive()` is the restoring force. **A need deficit *is* a displacement from the
set point.** That's the whole pattern for a needs-driven agent, see
[building an agent](agents.md).

## 8. Talk to your other tools

```python
from emotion_algebra import convert, explain_loss

print(tuple(round(v, 2) for v in convert(prototype("anger"), "core", "pad")))
print(convert((-0.6, 0.8, 0.6), "pad", "core"))
print(explain_loss("circumplex", "core"))
```

```text
(-0.62, 0.62, 0.6)
AffectState(positivity=0, negativity=0.6, potency=0.6, arousal=0.8, unpredictability=0)
reading from circumplex [lossy]: potency and unpredictability. This is why the circumplex cannot tell anger from fear: they differ on potency, and it has no potency axis. Valence and arousal themselves are carried exactly.
```
Every model converts to every other, and every conversion tells you what it
destroys. See [interop](interop.md).

## 9. Ask the library how much to trust itself

```python
from emotion_algebra import evidence

for key in ("circumplex", "valence.bipolarity", "lovheim.cube", "plutchik.antipodal"):
    print(key, evidence.grade_of(key))
```

```text
circumplex established
valence.bipolarity contested
lovheim.cube speculative
plutchik.antipodal metaphor
```

`evidence.report()` returns the whole table, with citations. See [evidence](evidence.md).

---

## Where next

- Building something that feels over time → **[agents](agents.md)**
- Want to know *why* these axes → **[the model](theory.md)**
- Want the formal algebra → **[the laws](core-laws.md)**
- Came here for `joy + trust == love` → **[the models](models.md)**

---
[Home](index.md) · [The model →](theory.md)
