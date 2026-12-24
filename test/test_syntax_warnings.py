"""Python 3.12 and later show a SyntaxWarning to the user for a bad escape in a string."""
import pathlib
import warnings

import emotion_algebra


def test_no_module_has_a_syntax_warning():
    files = sorted(pathlib.Path(emotion_algebra.__file__).parent.rglob("*.py"))
    assert files
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for path in files:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
