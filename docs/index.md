# emotion-algebra documentation
<!-- agent-hint
covers: the reading order of the docs and one line for each page
source: docs/
generated: no
verify: diff <(ls docs/*.md | grep -v index.md | xargs -n1 basename | sort) <(grep -o '([A-Za-z_-]*\.md)' docs/index.md | tr -d '()' | sort -u) && python3 -c 'import re,sys,subprocess;t=open("docs/index.md").read();c,o=re.findall("(?s)```python\n((?:(?!```).)*?)```\n\n```text\n(.*?)```",t)[0];import inspect,emotion_algebra as m;f=re.findall(r"(?m)^    (\w+), +# ",t);assert f==list(m.CORE_AXES) or f==list(inspect.signature(m.AffectState).parameters),f;sys.exit(subprocess.run([sys.executable,"-c",c],capture_output=True,text=True).stdout!=o)'
see: quickstart.md
-->

A library for representing, reasoning about, and computing with emotion.

```bash
uv pip install --prerelease=allow emotion-algebra
```

## Pages

In reading order:

| Page | What you get there |
| --- | --- |
| [Quickstart](quickstart.md) | A first use of the library |
| [The model](theory.md) | Why these five coordinates |
| [Evidence](evidence.md) | Each construct, its grade and its citation |
| [Building an agent](agents.md) | Set points, drives, temperament |
| [State and timeline](state.md) | Accumulation over the four Hourglass axes |
| [Core laws](core-laws.md) | The laws of the affect core |
| [Appraisal](appraisal.md) | From events to emotions |
| [Neurochemistry](neurochemistry.md) | Neuromodulators as computational roles |
| [Lövheim cube](lovheim.md) | The three-monoamine model |
| [Interop](interop.md) | Conversion between models |
| [Valence and arousal](valence_arousal.md) | Valence, arousal, type and polarity |
| [Text and emoji](text_emoji.md) | Emotion from text and emoji |
| [The models](models.md) | Each model, its grade and its maps |
| [Emotion taxonomy](taxonomy.md) | The 24 named emotions and the name collisions |
| [Feelings](feelings.md) | Plutchik's dyads |
| [Emotion algebra](algebra.md) | The Hourglass operators |
| [Hourglass laws](laws.md) | The laws of the Hourglass algebra |
| [CLI reference](cli.md) | The command line |
| [API reference](api_reference.md) | The public symbols |

## The one idea

If you read nothing else, read this.

Anger and fear are **both unpleasant** and **both highly aroused**. So a model
with only valence and arousal, which is almost every model, *cannot tell them
apart*.

What separates them is **control**. Anger is what you feel when something is wrong
and you can act on it. Fear is what you feel when you can't.

That axis, `potency`, is why this library exists:

```python
from emotion_algebra import dominant, prototype

anger = prototype("anger")  # unpleasant, aroused, potency +0.60
fear = prototype("fear")    # unpleasant, aroused, potency -0.60
print(dominant(anger.blend(fear, 0.5)))
```

```text
distress
```
A model built on Plutchik's wheel places anger and fear at *opposite ends of one
axis*, so that blend comes out as the **zero vector**, perfect neutrality. Blend
the two most intense negative states a person can have, and get *calm*.

Everything else in these docs follows from taking that seriously.

---

## The five coordinates

```python
AffectState(
    positivity,        # [0, 1]   how good it feels
    negativity,        # [0, 1]   how bad it feels     (yes, both at once)
    potency,           # [-1, 1]  how in-control you feel
    arousal,           # [0, 1]   how activated you are
    unpredictability,  # [0, 1]   how unexpected it is
)
```
Derived for free:

- **`valence`** = `positivity − negativity`, the familiar single number, when you
  want it.
- **`ambivalence`** = `min(positivity, negativity)`, what that single number
  destroys. Graduation day is genuinely happy *and* sad, and a signed axis cannot
  say so.

## What the library will not do

- **No negation.** Sadness is not "minus joy", it has its own pull (withdraw,
  seek help), and that is not "negative approach".
- **No addition.** Emotions do not sum. They **mix**. A convex mixture stays inside
  the space. Addition leaves it.
- **No pretending.** Every conversion between models declares what it destroys,
  and every construct declares how well-evidenced it is.
