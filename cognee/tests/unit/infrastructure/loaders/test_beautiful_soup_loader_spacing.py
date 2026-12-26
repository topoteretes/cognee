"""Test whitespace preservation in BeautifulSoupLoader text extraction."""

import pytest

pytest.importorskip("bs4")

from cognee.infrastructure.loaders.external.beautiful_soup_loader import BeautifulSoupLoader


@pytest.mark.asyncio
async def test_css_extraction_preserves_word_boundaries(tmp_path):
    """Ensure CSS extraction keeps words apart and separates block elements."""
    html_content = (
        "<html><body><article>"
        '<p>Hello <b>brave</b> new <a href="/x">world</a>.</p>'
        "<ul><li>first item</li><li>second item</li></ul>"
        "<table><tr><td>Alice</td><td>30</td></tr></table>"
        "</article></body></html>"
    )
    path = tmp_path / "page.html"
    path.write_text(html_content, encoding="utf-8")

    loader = BeautifulSoupLoader()
    text = await loader.load(str(path), persist=False)

    # Normalize whitespace to check word boundaries and block separation
    normalized = " ".join(text.split())
    expected = "Hello brave new world. first item second item Alice 30"

    assert normalized == expected
