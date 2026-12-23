# emotion-algebra

A library that represents and computes emotion. The affect core is `AffectState`, with five coordinates. Other models (Plutchik, Hourglass, PAD, circumplex, Lövheim, neuromodulators) convert through it.

Work goes to `dev`. `master` holds stable releases.

## Repository map

| Path | Content |
| :--- | :--- |
| `emotion_algebra/affect.py`, `prototypes.py`, `readout.py` | Core state, named prototypes, labels |
| `emotion_algebra/homeostasis.py`, `tendency.py` | Set point, relaxation, action readiness |
| `emotion_algebra/appraisal.py`, `needs.py` | Appraisal and need deficits to emotion |
| `emotion_algebra/neuro.py`, `lovheim.py`, `pad.py`, `projection.py`, `views.py` | Other models and conversion |
| `emotion_algebra/plutchik.py`, `composite_emotions.py`, `feelings.py`, `state.py` | Hourglass and Plutchik algebra, state |
| `emotion_algebra/neural.py`, `deepmoji.py`, `emoji.py`, `multilingual.py`, `lang.py` | Text and emoji input |
| `emotion_algebra/evidence.py`, `provenance.py` | Grade and source of each construct and number |
| `emotion_algebra/__main__.py` | The `emotion-algebra` command |
| `scripts/` | Fit and check scripts for the probes and prototypes |
| `docs/` | The documentation, see `docs/index.md` |
| `SPECIFICATION.md` | Specification of the Hourglass and Plutchik types |
| `test/`, `examples/` | Test suite and runnable scripts |

## Setup and test

```bash
uv venv
uv pip install --python .venv/bin/python --prerelease=allow -e ".[test]"
.venv/bin/pytest test/
.venv/bin/pytest test/ --cov=emotion_algebra
uvx ruff check .
```

No extra installs ruff. The tree has ruff findings, and the CI lint job reports them
but does not fail. Add none.

The `neural` and `multilingual` extras download models on first use.

## Rules

- `numpy` is the only core dependency. Other packages go in an extra, imported on use.
- The text layer does not detect the language. It reads text as English unless `lang` is set, and it refuses a `lang` code that it has no evaluated encoder for.
- The affect core has no negation, addition or subtraction.
- Give each construct a grade in `evidence.py`.
- Give each number a row in `provenance.py` with `register_constant`. Only a number that is a fact about a format goes on the `STRUCTURAL` list in `test/test_provenance.py` instead.
- After a change to a constant, run `python scripts/robustness.py` and paste its output into `docs/evidence.md`. A test compares the two.
- Laws in `docs/laws.md` and `docs/core-laws.md` have tests in `test/test_laws.py` and `test/test_core_laws.py`.
- A conversion view that loses information declares what it loses.
- Release automation writes `emotion_algebra/version.py`. Do not edit it.
