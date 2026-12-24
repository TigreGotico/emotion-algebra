# Text & emoji
<!-- agent-hint
covers: how to get emotion from text and emoji
source: emotion_algebra/neural.py, emotion_algebra/multilingual.py, emotion_algebra/emoji.py, emotion_algebra/lang.py
generated: no
verify: python3 -c "import re,subprocess,sys,tempfile;p=re.findall(r'\x60{3}python\n(.*?)\x60{3}(?:\n\n\x60{3}text\n(.*?)\x60{3})?',open('docs/text_emoji.md').read(),re.S);d=tempfile.mkdtemp();subprocess.run([sys.executable,'-c','import emotion_algebra as e;e.affect_from_text(chr(97))'],cwd=d,capture_output=True);sys.exit(not p or any((r:=subprocess.run([sys.executable,'-c',c],cwd=d,capture_output=True,text=True)).returncode and 'emotion-algebra[multilingual]' not in r.stderr or o and r.stdout!=o for c,o in p))"
see: models.md
-->

Getting emotion out of language.

## Text

```python
from emotion_algebra import affect_from_texts, dominant

angry, afraid = affect_from_texts([
    "This is the third time your app has lost my work. Fix it.",
    "I don't know if I'm doing this right and I'm scared I've broken something.",
])
for s in (angry, afraid):
    print(round(s.valence, 2), round(s.potency, 2), dominant(s))
```

```text
-0.43 0.16 disgust
-0.47 -0.42 apprehension
```
Near-identical valence. **Opposite potency.** One user will escalate. The other
will quietly leave.

Batch with `affect_from_texts`, the forward pass dominates the cost, so one call
with a hundred strings is far cheaper than a hundred calls.

## How it works

**DeepMoji** (Felbo et al. 2017) was trained on **1.2 billion tweets** to predict
which emoji a message carried. It has no theory of emotion at all, which is
exactly why it is worth listening to. It is a representation of how people
*actually write* when they feel things.

A linear probe, shipped with the package as
`emotion_algebra/deepmoji_probe.json`, maps the 64 emoji probabilities and eight
typographic cues onto the affect core. Its arousal weights were fitted on
**EmoBank** (Buechel & Hahn 2017) human ratings, the other axes on
**GoEmotions** (Demszky et al. 2020) label prototypes. Text input needs the `neural` extra.

The model weights (about 90 MB) download on first use and are cached. The first
call prints a download line to standard output.

```python
import numpy as np
from emotion_algebra import affect_from_features

features = np.zeros((2, 64))  # (n, 64) DeepMoji features
texts = ["first text", "second text"]  # the typographic cues need the texts
print(len(affect_from_features(features, texts)))
```

```text
2
```
## What it is good at, and what it is not

Emoji carry hedonic tone. Typography carries activation: exclamation density,
capitals ratio, stretched vowels (`sooo`), length, ellipses and intensifiers.
The probe gives the typographic cues weight for arousal only.

DeepMoji reads `!` as excitement, and excitement looks positive to it. So the
encoder reads the text with emphasis stripped, while the typographic cues read the
original. Emphasis changes how loud a text is, not whether it is good or bad.

```python
from emotion_algebra import affect_from_text

for text in ["this is wonderful", "this is wonderful!!!", "THIS IS COMPLETELY UNACCEPTABLE!!!"]:
    s = affect_from_text(text)
    print(round(s.arousal, 2), round(s.valence, 2), text)
```

```text
0.52 0.56 this is wonderful
0.95 0.56 this is wonderful!!!
0.9 -0.51 THIS IS COMPLETELY UNACCEPTABLE!!!
```

The DeepMoji model downloads on first use to `~/.cache/deepmoji`. Set `DEEPMOJI_CACHE`
to use another directory.

## Emoji

```python
from emotion_algebra import from_emoji, score_emojis

print(from_emoji("😡"))
print(score_emojis("shipping today 🎉🎉").snapshot())
```

```text
rage
[0. 0. 4. 0.]
```
A direct emoji→emotion map, extensible with `register_emoji`. Note that
`affect_from_text` already handles emoji well, DeepMoji was trained on exactly
this signal, so reach for the map when you want an explicit, auditable lookup
rather than a learned one.

`register_emoji` lasts for one process:

```python
from emotion_algebra import from_emoji, register_emoji

register_emoji("🤖", "trust")
print(from_emoji("🤖"))
```

```text
trust
```

To extend the map for every user, edit `_EMOJI_EMOTION_MAP_RAW` in
`emotion_algebra/emoji.py`:

1. Use an emotion name that `get_emotion` accepts.
2. Cite the basis for the reading in the comment of the entry.

## No word lexicon

The library has no word-to-emotion lexicon. A bag of words has no syntax and no
word senses, so it can read "I'm scared I've broken something" as anger.

## The language boundary

**The text layer does not detect the language of a text.** It reads every text as
English unless you pass `lang`:

| `lang` | What happens |
|---|---|
| not set, or `"en"` | DeepMoji and the English cues read the text, whatever its language |
| `"pt"`, `"ar"` | the [experimental multilingual probe](#portuguese-and-arabic-experimental) reads it |
| any other code | `UnsupportedLanguageError` |

So a text in another language without `lang` gives a wrong number and no error. This
Arabic sentence means "I am very angry with you":

```python
from emotion_algebra import affect_from_text, dominant
from emotion_algebra.lang import UnsupportedLanguageError

print(dominant(affect_from_text("أنا غاضب جدا منك")))
try:
    affect_from_text("Ich bin wütend", lang="de")
except UnsupportedLanguageError:
    print("refused")
```

```text
interest
refused
```

Find the language first, and pass it.

DeepMoji was trained on English tweets. The eight typographic cues around it are
English orthography, `?` is the question mark, capital letters are shouting,
`([a-z])\1{2,}` is a stretched word, and *very / really / totally* are the
intensifiers. Give that pipeline a sentence of Arabic and none of it holds:

| cue | on Arabic |
|---|---|
| `?` count | Arabic asks questions with **`؟`** (U+061F). Reads **0.0 on every Arabic question ever written.** |
| CAPS ratio | Arabic is **caseless**. Not "rarely capitalised", the category does not exist. Reads **0.0 forever.** |
| `([a-z])\1{2,}` | Matches **no Arabic at all.** |
| intensifier list | Contains **no Arabic words.** |

And the emphasis-stripping guard, the thing that stops `!` being read as
excitement and quietly neutralising the valence of *"this is unacceptable!!!"*, is an ASCII regex. On Arabic it matches nothing, so the guard silently does
nothing and the bug it exists to prevent comes straight back.

**None of this raises** when `lang` is not set. It returns an `AffectState`: five plausible floats, with
no indication that four of the eight arousal cues were structurally dead and the
encoder was reading a language it has never seen. An affect reading is consumed
as *evidence* by everything downstream of it, the tendency it implies, the drive
it creates, the reply it shapes. A wrong one does not degrade that decision, it
corrupts it, silently, forever.

So the text layer refuses each `lang` code that it has no evaluated encoder for. **A
confident wrong number is worse than no number.**

### What is *not* refused

Only the `text → AffectState` arrow is language-bound. Everything else in the
library, appraisal, tendency, homeostasis, the neuromodulator readout, blending,
the distance metric, operates on five floats and has never seen a word. If you
can produce an `AffectState` for Portuguese or Arabic by some other means, the
entire rest of the library works on it unchanged.

### Language profiles

`emotion_algebra.lang` describes what each language's typography actually *does*.
The eight features are defined as **functional channels**, emphasis,
questioning, shouting, elongation, length, trailing-off, intensification, and
each `LanguageProfile` says how its language realises them.

```python
from emotion_algebra import CHANNELS, typographic_features

features, available = typographic_features("لماذا؟؟", lang="ar")
print(features[CHANNELS.index("questioning")])
```

```text
0.4
```
The interesting case is shouting. Arabic cannot capitalise, but Arabic writers do
stretch words for emphasis with the **kashida** (tatweel, U+0640): `مرحبـــــا` is
the written equivalent of raising your voice. Same channel, same feature index,
different orthography.

Where a language realises a channel with *nothing at all*, the profile says so,
and `typographic_features` returns an **availability mask** alongside the values.
A missing channel is then a known absence rather than a silent zero, which is
the difference between *missing data* and *evidence of calm*, and they are not
the same thing.

## Portuguese and Arabic, experimental

```bash
uv pip install "emotion-algebra[multilingual]"
```

```python
from emotion_algebra import affect_from_text

affect_from_text("Não sei se estou a fazer isto bem", lang="pt")
```

English goes through DeepMoji. Portuguese and Arabic go through
`paraphrase-multilingual-MiniLM-L12-v2` and a probe that was fitted on English
gold only (`emotion_algebra/multilingual_probe.json`). The method relies on the
encoder placing a sentence and its translation close together. The probe file
records its held-out English correlations: valence 0.565, arousal 0.502.

The transfer is tested on [XED](https://github.com/Helsinki-NLP/XED) by
`scripts/validate/eval_multilingual.py`. The evidence register gives this result:

- Portuguese transfers: potency stays the axis that separates anger from fear.
- Arabic transfers only partly: unpredictability dominates. The anger and fear
  distinction on potency is **not** established for Arabic.

The XED labels for both languages are projected across subtitle alignments, so
they are weak gold. The Portuguese set is the `pt` file of XED. XED has a separate
`br` file for Brazilian Portuguese, which is not evaluated.

### Why the prototypes are not translated

Only the names are translated. The coordinates stay canonical and
language-neutral, because the library has not fitted or checked them in another
language:

- **Arabic.** No human-rated Arabic norms with valence, arousal and dominance were
  located. ANLAW (Azar & Sorace, AMLaP 2021) rates 422 Lebanese Arabic words on
  valence and arousal, but not on dominance. The Arabic entries in the widely-used
  NRC lexicon family are *machine translations* of English sentiment scores. They
  record the judgements of English raters, so they are not used here.
- **Portuguese.** Soares et al. (2012) give valence, arousal and dominance for 1,034
  European Portuguese words ([DOI 10.3758/s13428-011-0131-7](https://doi.org/10.3758/s13428-011-0131-7)).
  The ratings are in the open supplement. The prototypes are not yet compared with
  them.

`prototypes.cross_lingual_transfer` is graded `CONTESTED` for this reason:
GRID supports the four *dimensions* replicating across cultures, but not the
*per-term positions*.

## Emotion names in other languages

`dominant()` and `label()` take a `lang=`, and the CLI takes `--lang`:

```python
from emotion_algebra import dominant, prototype

mixed = prototype("fúria").blend(prototype("رعب"), 0.5)
for lang in ("en", "pt", "ar"):
    print(dominant(mixed, lang=lang))
```

```text
distress
angústia
كرب
```
**This translates names. It does not translate coordinates**, and the distinction
is the whole point.

`raiva` returns the same point in the core as `anger` because this library
*assumes* it is the same point, not because it has checked. The Portuguese norms of
Soares et al. (2012) make a check possible. For Arabic, no norms with dominance were
located. So `prototypes.cross_lingual_transfer` is graded
`CONTESTED`, and a translated label is a **label**, never a finding about
Portuguese or Arabic emotion terms.

The probabilities are byte-identical in every language. Only the keys move.
---
[← Valence & arousal](valence_arousal.md) · [Home](index.md) · [The models →](models.md)
