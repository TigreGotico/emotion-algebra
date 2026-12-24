"""The neural extra is optional: the core imports and works without it."""
import subprocess
import sys

import pytest

HINT = 'uv pip install "emotion-algebra[neural]"'


def _without_deepmoji(monkeypatch):
    monkeypatch.setitem(sys.modules, "deepmoji_onnx", None)


def test_core_api_works_without_deepmoji_onnx():
    code = (
        "import sys; sys.modules['deepmoji_onnx'] = None\n"
        "import emotion_algebra as ea\n"
        "s = ea.AffectState(positivity=0.8, arousal=0.6)\n"
        "r = ea.relax(s, dt=10.0)\n"
        "p = ea.perturb(s, {'negativity': 0.3})\n"
        "a = ea.action_readiness(p)\n"
        "assert isinstance(a, dict) and a\n"
        "assert 0.0 <= r.positivity < s.positivity\n"
        "assert p.negativity > 0.0\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_adapter_names_the_neural_extra_when_missing(monkeypatch):
    _without_deepmoji(monkeypatch)
    from emotion_algebra.deepmoji import DeepMojiONNXAdapter

    with pytest.raises(ImportError) as err:
        DeepMojiONNXAdapter()
    assert HINT in str(err.value)


def test_neural_model_names_the_neural_extra_when_missing(monkeypatch):
    _without_deepmoji(monkeypatch)
    from emotion_algebra import neural

    neural._model.cache_clear()
    with pytest.raises(ImportError) as err:
        neural._model()
    assert HINT in str(err.value)
