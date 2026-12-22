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


@pytest.mark.parametrize("action,reasons", list(itertools.product(
    ["USE NOW: Saka → Palmer", "CLOSE CALL – either is fine"],
    [[], None, ["Beats rolling by 1.5 pts over 6 GWs.", "Saka <out> & 'doubtful'"]],
)))
def test_every_banner_variant_is_one_line_with_no_confidence_or_risk(action, reasons):
    html = decision_banner_html("Transfer Decision", action, reasons)
    assert_safe_for_markdown(html)
    assert "\n" not in html
    assert "CONFIDENCE" not in html.upper() and "Risk" not in html
    assert html.startswith("<div class='rec-box'>") and html.endswith("</div>")   # one neutral style
    assert html.count("<li") == len(reasons or [])


def test_a_reason_can_carry_an_info_mark_with_its_explanation():
    html = decision_banner_html("Captain", "Haaland", [("2.5 ahead of Ødegaard, the next best.", "Score <help>"),
                                                       "plain line"])
    assert "2.5 ahead of Ødegaard, the next best. <span title='Score &lt;help&gt;'" in html and "&#9432;" in html
    assert html.count("&#9432;") == 1 and "\n" not in html


def test_the_captain_gain_in_plain_words():
    from ui_html import CAPTAIN_SCORE_HELP, PROJECTED_POINTS_HELP, captain_gain_text
    text, help_txt = captain_gain_text(("Ødegaard", 1.3, 1.3, "Cap EV"))
    assert text == "about 1.3 pts more than Ødegaard as captain" and "Cap EV" not in text
    assert help_txt == CAPTAIN_SCORE_HELP and "projected points doubled" in help_txt
    assert captain_gain_text(("Saka", 0.1, 0.1, "xPts")) == ("about 0.1 pts more than Saka as captain",
                                                            PROJECTED_POINTS_HELP)


def test_banner_escapes_text():
    html = decision_banner_html("<b>T</b>", "A & B", ["x < y"])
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
