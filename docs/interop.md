# Interop
<!-- agent-hint
covers: how to convert between models and what is lost
source: emotion_algebra/projection.py, emotion_algebra/views.py, emotion_algebra/pad.py
generated: no
verify: python3 -c "import re,subprocess,sys,tempfile;p=re.findall(r'\x60{3}python\n(.*?)\x60{3}(?:\n\n\x60{3}text\n(.*?)\x60{3})?',open('docs/interop.md').read(),re.S);d=tempfile.mkdtemp();sys.exit(not p or any((r:=subprocess.run([sys.executable,'-c',c],cwd=d,capture_output=True,text=True)).returncode or o and r.stdout!=o for c,o in p))"
see: valence_arousal.md
-->

Every model converts to every other, and **every conversion tells you what it
destroys**.

```python
from emotion_algebra import convert, conversion_views, prototype

print(conversion_views())
print(tuple(round(v, 2) for v in convert(prototype("anger"), "core", "pad")))
print(convert((-0.6, 0.8, 0.6), "pad", "core"))
```

```text
['core', 'circumplex', 'hourglass', 'lovheim', 'neuro', 'pad', 'plutchik']
(-0.62, 0.62, 0.6)
AffectState(positivity=0, negativity=0.6, potency=0.6, arousal=0.8, unpredictability=0)
```
## Conversion through the core

Conversions route through the core. N models need 2N maps, not N².

```
   Hourglass ─┐                    ┌─ PAD
   Plutchik ──┼──►  AFFECT CORE  ◄─┼─ circumplex
   Lövheim ───┘                    └─ NeuroState
```
Every pair is reachable, **always**. A test asserts the graph is total.

## Fidelity

Each view declares how much survives the trip.

| Fidelity | Meaning |
| --- | --- |
| `EXACT` | Bijective on its subspace. Round-trips to machine precision. |
| `LOSSY` | Information is provably discarded, and `explain_loss` says what. |
| `HEURISTIC` | Calibrated rather than derived. The numbers are a judgement call, and the target model may not be well-evidenced at all. |

```python
from emotion_algebra import explain_loss, fidelity

print(fidelity("pad", "core"))
print(fidelity("hourglass", "pad"))  # the weakest leg wins
print(explain_loss("circumplex", "core"))
```

```text
lossy
heuristic
reading from circumplex [lossy]: potency and unpredictability. This is why the circumplex cannot tell anger from fear: they differ on potency, and it has no potency axis. Valence and arousal themselves are carried exactly.
```
A conversion that loses information is fine. One that loses it **silently** is not.

## PAD / VAD

Most of the field speaks **PAD**, Pleasure, Arousal, Dominance (Mehrabian &
Russell 1974), also called **VAD** when Pleasure is named Valence. It is what the
NRC-VAD lexicon and most dimensional emotion regressors emit.

The mapping is a **coordinate drop**:

| PAD | core |
| --- | --- |
| Pleasure | `valence` |
| Arousal | `arousal` |
| Dominance | `potency` |

That's it. No fitted weights, no regression, no unreachable region, because the
core *has* a potency axis, and PAD's dominance is what it looks like from
outside.

```python
from emotion_algebra import convert, prototype

for name in ("anger", "fear"):
    p, a, d = convert(prototype(name), "core", "pad")
    print(f"{name}: P={p:+.2f} A={a:.2f} D={d:+.2f}")
```

```text
anger: P=-0.62 A=0.62 D=+0.60
fear: P=-0.52 A=0.64 D=-0.60
```
Look at what PAD's third axis is *for*: anger and fear are nearly identical in
Pleasure and Arousal and differ almost entirely on Dominance. That is the single
most-replicated fact about dominance in the literature, and it is why PAD needs a
third axis at all.

**What PAD loses:** `unpredictability` (it has no such axis), and **ambivalence**, a single signed Pleasure cannot represent positivity and negativity co-active, so
bittersweet reads as mild.

> **A caveat worth knowing.** The core's `potency` means *appraised coping*, > "can I act on this?", while PAD's dominance, as humans rate it, means how
> in-control you *feel* while in the grip of the state. They correlate at r≈0.46,
> and they are not the same construct: people rate `rage` as *less* dominant than
> `anger`, because being enraged is not being in control. The ordering that
> matters (anger above fear) holds in both. The magnitudes do not transfer. See
> [evidence](evidence.md).

## Russell's circumplex

An even simpler drop: `(valence, arousal)`.

```python
from emotion_algebra import convert, prototype

for name in ("anger", "fear"):
    print(tuple(round(v, 2) for v in convert(prototype(name), "core", "circumplex")))
```

```text
(-0.62, 0.62)
(-0.52, 0.64)
```
Note those two are **almost the same point**. The circumplex cannot tell anger
from fear, which is the honest, structural limit of every valence/arousal model,
and it is why the library reports it rather than papering over it.

## The other models

`plutchik`, `hourglass` and `lovheim` are registered views too, faithful
implementations of their authors' models, each graded. See
[the models](models.md).

```python
from emotion_algebra import explain_loss, fidelity

print(fidelity("core", "lovheim"))
print(explain_loss("hourglass", "core")[:120])
```

```text
heuristic
reading from hourglass [heuristic]: Sensitivity conflates negative valence with potency: it is unpleasant at BOTH poles 
```
## Registering your own

```python
from emotion_algebra import AffectState
from emotion_algebra.projection import Fidelity, register_view

register_view(
    "my_model",
    to_core=lambda x: AffectState(arousal=x),
    from_core=lambda s: s.arousal,
    fidelity=Fidelity.LOSSY,
    loses="everything except arousal",  # required unless EXACT
)
```
A lossy view that does not declare its loss raises `ValueError`. That is
deliberate.

---
[← The Lövheim cube](lovheim.md) · [Home](index.md) · [Valence & arousal →](valence_arousal.md)
