import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEAM_ID = 5558831


import pytest  # noqa: E402


@pytest.fixture
def fresh_streamlit_cache():
    """Tests that point FPL_DATA_DIR at other files: load_all_data is cached by team ID across
    AppTest runs in one process, so clear Streamlit's cache before and after."""
    import streamlit as st
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def goto(at, page: str) -> None:
    """Open one of the app's pages in an AppTest the way the step-B navigation does: its URL path and, for
    Home and Players, its ?view= (app_nav.WHERE: the old page names). AppTest.switch_page needs a page file;
    the app's pages are functions in one script, so the page is picked by its URL path's hash."""
    import app_nav
    from streamlit.util import calc_md5
    path, view = app_nav.WHERE[page]
    at._page_hash = calc_md5(path)
    if page == "My Squad":    # step C: My Squad's sections are Home's "More about my team"
        at.session_state["fl_more_team"] = True
    if view:
        at.query_params["view"] = view
    elif "view" in at.query_params:
        del at.query_params["view"]


def notices(at) -> list[str]:
    """The page's one-line notices in its top slot (ui_html.notice_html: not started, FPL isn't answering), as
    plain text."""
    import html
    import re
    return [html.unescape(re.sub(r"<[^>]+>", "", str(m.value))) for m in at.markdown
            if "fl-notice" in str(m.value) and "<style" not in str(m.value)]
