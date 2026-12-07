"""Build single-file HTML decks that open anywhere with no other files.

Inlines colors_and_type.css (with every @font-face font as base64), every
<img src="assets/..."> as a base64 data URI, and deck-stage.js. Run after editing
index.html or technical.html:

    python3 build_standalone.py

Writes dist/trade_risk_summary.html and dist/trade_risk_technical.html. dist/ is
not committed: the base64 font data trips secret scanners, so build it on demand.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DECKS = {"index.html": "trade_risk_summary.html", "technical.html": "trade_risk_technical.html"}
MIME = {".ttf": "font/ttf", ".svg": "image/svg+xml", ".png": "image/png"}


def data_uri(path: Path) -> str:
    return f"data:{MIME[path.suffix]};base64,{base64.b64encode(path.read_bytes()).decode()}"


def inline_css() -> str:
    css = (HERE / "colors_and_type.css").read_text()
    return re.sub(
        r"url\(['\"]?(fonts/[^'\")]+)['\"]?\)",
        lambda m: f"url('{data_uri(HERE / m.group(1))}')",
        css,
    )


def build(src: str) -> str:
    html = (HERE / src).read_text()
    link = '<link rel="stylesheet" href="colors_and_type.css">'
    assert link in html, f"{src}: stylesheet link not found"
    html = html.replace(link, f"<style>\n{inline_css()}\n</style>")
    html = re.sub(
        r'src="(assets/[^"]+)"',
        lambda m: f'src="{data_uri(HERE / m.group(1))}"',
        html,
    )
    script = '<script src="deck-stage.js"></script>'
    assert script in html, f"{src}: deck-stage.js script tag not found"
    # Check the deck markup before the runtime goes in (its comments mention file names).
    leftovers = re.findall(r'(?:src|href)="(?!data:|#|https?:)[^"]+"', html.replace(script, ""))
    assert not leftovers, f"{src}: unresolved local references {leftovers}"
    js = (HERE / "deck-stage.js").read_text().replace("</script>", "<\\/script>")
    html = html.replace(script, f"<script>\n{js}\n</script>")
    return html


def main() -> None:
    out = HERE / "dist"
    out.mkdir(exist_ok=True)
    for src, dst in DECKS.items():
        (out / dst).write_text(build(src))
        print(f"{src} -> dist/{dst} ({(out / dst).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
