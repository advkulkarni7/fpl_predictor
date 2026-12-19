"""HTML for st.markdown stays on one line, so Markdown never turns part of it into a code block (I-DL-2)."""
import itertools
import re

import pytest

from ui_html import decision_banner_html, html_one_line, safe_text

# Markdown's rule that broke the banners: after a blank (or whitespace-only) line, a line indented by
# 4+ spaces or a tab is a code block, shown as raw text.
CODE_BLOCK_AFTER_BLANK = re.compile(r"\n[ \t]*\n(?: {4}|\t)")


def assert_safe_for_markdown(html: str) -> None:
    lines = html.split("\n")
    assert not any(not line.strip() for line in lines), "blank line survives"
    assert not any(line != line.lstrip() for line in lines), "indented line survives"


@pytest.mark.parametrize("risk,confidence,reasons", list(itertools.product(
    ["High", "Medium", "Low", None],
    [None, 0.0, 71.6],
    [[], ["Gain +1.2 pts over 5 GWs", "Saka <out> & 'doubtful'"]],
)))
def test_every_banner_variant_is_one_line(risk, confidence, reasons):
    html = decision_banner_html("Transfer Decision", "USE NOW: Saka → Palmer", confidence, reasons, risk)
    assert_safe_for_markdown(html)
    assert "\n" not in html
    assert ("CONFIDENCE" in html) == (confidence is not None)
    assert ("Risk:" in html) == bool(risk)
    assert html.count("<li") == len(reasons)


def test_near_tie_banner_shows_neither_confidence_nor_risk():
    html = decision_banner_html("Transfer Decision", "CLOSE CALL – either is fine", None,
                                ["+0.1 pts for using now"], None)
    assert_safe_for_markdown(html)
    assert "CONFIDENCE" not in html and "Risk:" not in html
    assert html.startswith("<div class='rec-box '>") and html.endswith("</div>")


def test_banner_escapes_text():
    html = decision_banner_html("<b>T</b>", "A & B", None, ["x < y"], None)
    assert "<b>" not in html and "&lt;b&gt;T&lt;/b&gt;" in html
    assert "A &amp; B" in html and "x &lt; y" in html


def test_html_one_line_drops_blank_lines_and_indentation():
    src = """
        <div>
            <span>a</span>
            {}
        </div>
        """.format("")
    assert CODE_BLOCK_AFTER_BLANK.search(src)          # the shape that broke the banner
    assert html_one_line(src) == "<div> <span>a</span> </div>"
    assert html_one_line("") == ""


def test_safe_text_escapes_quotes_for_attributes():
    assert safe_text("O'Neil \"x\"") == "O&#39;Neil &quot;x&quot;"
    assert safe_text(None) == ""
