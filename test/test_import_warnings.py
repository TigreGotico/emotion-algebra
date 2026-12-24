"""The package must compile without SyntaxWarning."""

import warnings
from pathlib import Path

import emotion_algebra


def test_modules_compile_without_syntax_warnings():
    package = Path(emotion_algebra.__file__).parent
    for path in sorted(package.glob("*.py")):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
