"""The shipped decks must open as single files with nothing beside them."""

import importlib.util
import re
from pathlib import Path

DECK = Path(__file__).resolve().parent.parent / "deck"


def _builder():
    spec = importlib.util.spec_from_file_location("build_standalone", DECK / "build_standalone.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_standalone_decks_have_no_external_or_local_references():
    b = _builder()
    for src in b.DECKS:
        html = b.build(src)
        assert "<link" not in html
        assert not re.search(r'<img[^>]+src="(?!data:)', html)
        assert not re.search(r"url\(['\"]?(?!data:)[^)]*\.(ttf|woff2?|svg|png)", html)
        assert html.count("data:font/ttf") == 12
        assert html.count("</script>") == 1
