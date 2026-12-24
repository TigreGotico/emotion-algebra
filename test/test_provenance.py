"""Every number in the library must say where it came from.

This is the test that makes the provenance registry more than documentation: a
new magic constant turns CI red until someone says what is behind it.
"""
import ast
import inspect
import pkgutil
import re
from importlib import import_module
from operator import attrgetter
from pathlib import Path

import pytest

import emotion_algebra
from emotion_algebra import provenance
from emotion_algebra.provenance import Provenance

#: Names that are structural rather than tunable: array shapes, scale bounds,
#: axis counts, version numbers. They encode a fact about the format, not a
#: judgement about emotion.
STRUCTURAL = {
    "AXIS_MAX",          # the Hourglass's own [-3, 3] bound
    "N_EMOJI",           # DeepMoji's output width
    "N_TYPO",            # our feature count
    "SCHEMA_VERSION",
    "MAX_EMOTION_DISTANCE",
    "MOOD_ALPHA",        # legacy EmotionalState
    "NEUTRAL_RADIUS",
    "BASELINE",
    "CORNERS",
    "CORNER_ANCHORS",
    "CORNER_POINTS",
    "AXES",
    "CORE_AXES",
    "MODULATORS",
    "PROBE_AXES",
    "N_EMBED",           # the encoder's output width
    "MAX_TOKENS",        # truncation bound: these are utterances, not documents
    "BATCH_SIZE",        # memory bound on the forward pass
    "ENCODER_THREADS",   # CPU courtesy, not a judgement about emotion
    "CHANNELS",
    "EVALUATED",
    "BASELINE_TEMPERAMENT",
    "SET_POINT",         # registered as homeostasis.SET_POINT
    "ORIGIN",
    "NEUTRAL",
    "DEFAULT_PREFERENCE",
    "SUPPORTED_SCHEMA_VERSIONS",
    "AMBIGUOUS_NAMES",
    "TEMPERATURE",       # registered as readout.TEMPERATURE
    "BASELINE_LEVEL",    # views.py re-exports neuro.BASELINE_LEVEL
}


class TestRegistry:
    def test_every_registered_constant_has_a_citation(self):
        for key, c in provenance.all_constants().items():
            assert c.cite.strip(), f"{key} has no citation"

    def test_untrustworthy_constants_explain_themselves(self):
        # A calibrated or assumed number must say what IS known, not just that
        # it was guessed.
        for c in provenance.guessed():
            assert c.note.strip(), f"{c.key} is {c.provenance} but says nothing"

    def test_no_assumed_constants_remain(self):
        # ASSUMED means "a bare number with no reason". Every one is a bug.
        # They must be justified, derived, or deleted.
        assumed = provenance.by_provenance(Provenance.ASSUMED)
        assert not assumed, (
            "unjustified constants: " + ", ".join(c.key for c in assumed)
        )

    def test_the_fitted_ones_name_the_script_that_fitted_them(self):
        # The script that wrote deepmoji_probe.json is not in the repository.
        for c in provenance.by_provenance(Provenance.FITTED):
            if c.key != "neural.PROBE":
                script = re.search(r"scripts/validate/\w+\.py", c.cite)
                assert script and (Path(__file__).parents[1] / script[0]).is_file(), c.key

    def test_report_renders(self):
        out = provenance.report()
        assert "where the numbers came from" in out
        assert "CALIBRATED" in out

    def test_counts_add_up(self):
        assert sum(provenance.counts().values()) == len(provenance.all_constants())

    def test_unknown_key_raises(self):
        with pytest.raises(KeyError):
            provenance.of("nope.not.a.constant")

    def test_a_constant_cannot_be_registered_twice(self):
        with pytest.raises(ValueError):
            provenance.register_constant(
                "readout.TEMPERATURE", 0.25, Provenance.CALIBRATED, cite="dup"
            )

    def test_a_constant_cannot_be_registered_without_a_citation(self):
        with pytest.raises(ValueError):
            provenance.register_constant(
                "test.blank", 1.0, Provenance.CALIBRATED, cite="   "
            )


class TestEveryMagicNumberIsRegistered:
    """The enforcement.

    Walk the package, find every module-level numeric constant, and require that
    it is either registered in `provenance.py` or listed as STRUCTURAL. A new
    magic number fails this test until someone says what is behind it.
    """

    @staticmethod
    def _module_constants():
        found = {}
        for info in pkgutil.iter_modules(emotion_algebra.__path__):
            if info.name.startswith("_") or info.name in ("version",):
                continue
            mod = import_module(f"emotion_algebra.{info.name}")
            for name, val in vars(mod).items():
                if name.startswith("_") or name.isupper() is False:
                    continue
                if inspect.ismodule(val) or inspect.isclass(val):
                    continue
                if isinstance(val, bool):
                    continue
                if isinstance(val, (int, float)):
                    found[f"{info.name}.{name}"] = val
                elif isinstance(val, (dict, tuple, list)):
                    # Only a container OF NUMBERS is a tunable table. A dict of
                    # strings or of Emotion objects is a registry, not a knob.
                    flat = val.values() if isinstance(val, dict) else val
                    nums = [
                        v for v in flat
                        if isinstance(v, (int, float)) and not isinstance(v, bool)
                    ]
                    if nums:
                        found[f"{info.name}.{name}"] = val
        return found

    def test_no_unregistered_magic_numbers(self):
        registered = set(provenance.all_constants())
        problems = []
        for key, value in self._module_constants().items():
            name = key.split(".", 1)[1]
            if name in STRUCTURAL or key in registered:
                continue
            problems.append(f"{key} = {value!r}")
        assert not problems, (
            "these numbers are not registered in provenance.py and are not "
            "declared STRUCTURAL:\n  " + "\n  ".join(sorted(problems))
        )


#: The modules in which every number needs a row, inside functions too.
CHECKED = ("homeostasis", "tendency", "appraisal", "neuro", "affect")


def _numbers(source: str) -> dict:
    """``{name: [numbers]}`` for every constant, class body and function in *source*.

    Every literal of a module-level statement counts. Inside a class body or a
    function, 0 and 1 (identities and scale bounds) and subscripts do not.
    A nested function belongs to the function around it. The numbers keep their
    source order and their repeats.
    """
    found = {}

    def collect(node, name, nested):
        if isinstance(node, ast.Subscript):
            collect(node.value, name, nested)
            return
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if not (nested and v in (0, 1)):
                    found.setdefault(name, []).append(v)
            return
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef) and isinstance(node, ast.ClassDef):
                collect(child, f"{name}.{child.name}", True)
            else:
                collect(child, name, nested)

    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            collect(node, node.name, True)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                collect(node.value, ast.unparse(target), False)
        else:
            collect(node, "<module>", False)
    return found


def _module_numbers(module: str) -> dict:
    path = Path(emotion_algebra.__file__).parent / f"{module}.py"
    return _numbers(path.read_text(encoding="utf-8"))


class TestTheRegisterMatchesTheCode:
    """Every number has a row, and every row names a real constant."""

    def test_the_scan_sees_every_kind_of_number(self):
        source = (
            "PUBLIC = 1\n"
            "FIRST = _second = 1.5\n"
            "_private: dict = {'a': {'b': -0.3}}\n"
            "STATE = AffectState(potency=0.15)\n"
            "NAMES = ('a', 'b')\n"
            "class C:\n"
            "    field: float = 0.5\n"
            "    def method(self, w=0.7):\n"
            "        def inner(x):\n"
            "            return x * 2.0\n"
            "        return inner(w)\n"
            "def bounds(x):\n"
            "    return min(1.0, max(0, x[2]))\n"
            "def halves(x, y):\n"
            "    return x / 4.0 + y / 2.0 + x / 4.0\n"
        )
        assert _numbers(source) == {
            "PUBLIC": [1], "FIRST": [1.5], "_second": [1.5],
            "_private": [0.3], "STATE": [0.15],
            "C": [0.5], "C.method": [0.7, 2.0], "halves": [4.0, 2.0, 4.0],
        }

    @pytest.mark.parametrize("module", CHECKED)
    def test_every_number_has_a_row(self, module):
        located = {c.locator for c in provenance.all_constants().values()}
        missing = {
            f"{module}.{name}": numbers
            for name, numbers in _module_numbers(module).items()
            if f"{module}.{name}" not in located
        }
        assert not missing, f"numbers with no row in provenance.py: {missing}"

    @pytest.mark.parametrize("key", sorted(provenance.all_constants()))
    def test_every_row_names_a_real_constant(self, key):
        row = provenance.of(key)
        module, name = row.locator.split(".", 1)
        live = attrgetter(name)(import_module(f"emotion_algebra.{module}"))
        if module in CHECKED:
            assert name in _module_numbers(module), f"{row.locator} holds no number"
        if isinstance(row.value, str):  # a table, described in words
            return
        if callable(live):
            literals = _module_numbers(module)[name]
            if module in CHECKED:
                assert list(row.value) == literals
            else:  # the row covers some of the literals: they appear in its order
                rest = iter(literals)
                assert all(v in rest for v in row.value.values())
        else:
            assert row.value == live

    def test_the_counts_in_the_docs_are_current(self):
        page = Path(__file__).parents[1] / "docs" / "evidence.md"
        rows = re.findall(r"^\| `([A-Z]+)` \|.*\| \*\*(\d+)\*\* \|$",
                          page.read_text(encoding="utf-8"), re.M)
        assert {tier.lower(): int(n) for tier, n in rows} == provenance.counts()
