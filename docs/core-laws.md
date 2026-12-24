# The laws of the affect core
<!-- agent-hint
covers: which laws the affect core obeys
source: emotion_algebra/affect.py, emotion_algebra/homeostasis.py
generated: no
verify: python3 -c "import re,subprocess,sys,tempfile;p=re.findall(r'\x60{3}python\n((?:(?!\x60{3}).)*?)\x60{3}\n\n\x60{3}text\n(.*?)\x60{3}',open('docs/core-laws.md').read(),re.S);d=tempfile.mkdtemp();sys.exit(not p or any(subprocess.run([sys.executable,'-c',c],cwd=d,capture_output=True,text=True).stdout!=o for c,o in p))"
see: appraisal.md
-->

**Is it still an algebra?** Yes, a better-specified one.

A *vector space* model says that emotions add, scale, and that every emotion has a
negation. That claim is false: it makes the average of maximal rage and maximal
terror come out as **calm**.

The true structure is three things at once, and each has laws that hold *exactly*, machine-checked in `test/test_core_laws.py` with `hypothesis`.

```
(S, blend)   is a barycentric algebra   (a convex space)
(S, d)       is a compact metric space
{relax_t}    is a contraction semigroup with a unique fixed point
```
---

## 1. `(S, blend)` is a barycentric algebra

A **barycentric algebra** (equivalently: a *convex space*) is a real, named
algebraic structure with exactly four axioms. The core satisfies all four.

```
idempotence            blend(a, a, w) = a                       for all w
unit                   blend(a, b, 0) = a    blend(a, b, 1) = b
skew-commutativity     blend(a, b, w) = blend(b, a, 1-w)
barycentric assoc.     blend(blend(a,b,p), c, q) = blend(a, blend(b,c,r), s)
                           where  s = 1 - (1-p)(1-q)   and   r = q/s
```
**Stone's theorem** (1949) says the models of this theory are exactly the convex
subsets of real vector spaces. Thus the model keeps its rigour without a
vector space: it says *precisely which subset of one* we live in.

Two consequences worth stating:

- **Closure is free.** A convex combination of points in the core is *always* in
  the core. `blend` never clamps, never saturates, never needs a guard. An
  additive algebra must clamp, and clamping breaks associativity.
- **Naive associativity is false**, and that is not a defect. A weight is a share
  of *what remains*, not a share of the whole, so the weights must be
  reparametrized, that is what the fourth axiom says. The library ships a
  concrete counterexample as a test, so nobody "fixes" it.

## 2. `(S, d)` is a metric space

```
d(a, b) >= 0
d(a, a) = 0
d(a, b) = d(b, a)
d(a, c) <= d(a, b) + d(b, c)
```
And a law that ties the metric to the algebra: a blend **lies between its
endpoints**, `d(a, blend(a,b,w)) <= d(a,b)`.

> Honest caveat: no study comparing Euclidean against angular distance on human
> similarity judgements was located. Euclidean is a reasonable default, not a
> validated choice.

## 3. `{relax_t}` is a contraction semigroup, and this is a *theorem*

This is the part that answers "what is the gravitational attractor?".

```
identity      relax(a, 0)                = a
semigroup     relax(relax(a, t1), t2)    = relax(a, t1 + t2)        EXACTLY
fixed point   relax(SET_POINT, t)        = SET_POINT
contraction   d(relax(a,t), relax(b,t))  = 2^(-t/h) · d(a, b)
```
The contraction factor is `2^(−t/h) < 1` for all `t > 0`. The core is a complete
metric space. So by the **Banach fixed-point theorem**, `SET_POINT` is the
**unique** fixed point, and *every* state converges to it, exponentially, from
anywhere.

That is not a design preference. It is a theorem, and the library tests it:

```python
from emotion_algebra import SET_POINT, prototype, relax

state = relax(prototype("terror"), dt=100_000, half_life=300)
print(state == SET_POINT)
```

```text
True
```
**And the attractor is not the origin.** Core affect is always on (Barrett &
Bliss-Moreau 2009), "lack of emotion" is not a state anything occupies. Rest is
a mildly positive, low-arousal *set point* (the positivity offset. Cacioppo &
Berntson). A test asserts that the state everything converges to has
`valence > 0` and is **not** the origin.

This is what a needs-driven agent needs: the set point is the attractor, `drive()`
is the restoring force, and a need deficit *is* a displacement from rest.

## 4. `intensify` is a partial monoid action

An action of `(ℝ≥₀, ×)` on the core:

```
unit            intensify(a, 1)                = a
composition     intensify(intensify(a,j), k)   = intensify(a, j·k)      [1]
annihilator     intensify(a, 0)                = ORIGIN
distributivity  intensify(blend(a,b,w), k)     = blend(intensify(a,k), intensify(b,k), w)   [1]
```
`[1]` holds where nothing clamps, the action is *partial*, because the core is
bounded. This is stated, not hidden.

Note the annihilator: scaling to zero lands on the **origin**, which is exactly
why the origin is a coordinate fact rather than a psychological state. Nothing
*relaxes* there. You can only get there by multiplying by zero.

Negative factors raise `ValueError`. There is no negation, and there will be no
negation by the back door.

---

## The laws that do not hold

An algebra is defined as much by what it refuses to do. These are tested too.

| | why |
|---|---|
| **no `__neg__`** | Sadness is not "minus joy". It has its own action readiness, withdraw, help-seek, which is not "negative approach". |
| **no `__sub__`** | Subtraction presupposes an additive inverse. There isn't one. |
| **no `__add__`** | Emotions do not sum. They *mix*. Addition leaves the space. Convex mixture cannot. |
| **no `__mul__`** | "Cross-axis product" was never an operation with a meaning. |

The Hourglass identity `-anger == fear` is the claim that the evidence refutes most clearly. Anger and fear are **neighbours**: both
unpleasant, both aroused, separated by *control*. It survives in the library as a
lexical fact about **Plutchik's wheel** (`grade: METAPHOR`), where it belongs,
and not as a law of the core.

---
[← State & timeline](state.md) · [Home](index.md) · [Appraisal →](appraisal.md)
