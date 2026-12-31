import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEAM_ID = 5558831
OFFLINE = ROOT / "tests" / "fixtures" / "offline"   # fixed data and FPL's answers, 23 Dec 2026 (offline_app)
OFFLINE_TEAMS = (5558831, 54837)                    # the teams it has answers for (54837: no chips left)


import pytest  # noqa: E402


@pytest.fixture(scope="session")
def offline_data(tmp_path_factory) -> Path:
    """tests/fixtures/offline/data's files, unzipped once: the data/ folder of 23 Dec 2026 16:34 UTC."""
    data = tmp_path_factory.mktemp("offline_data")
    for f in (OFFLINE / "data").glob("*.gz"):
        (data / f.name[:-3]).write_bytes(gzip.decompress(f.read_bytes()))
    return data


@pytest.fixture
def offline_app(monkeypatch, offline_data, fresh_streamlit_cache) -> list:
    """The app on fixed data and FPL's recorded answers, never the network (GitHub's Tests open pages with it: audit
    A14-08): FPL_DATA_DIR is offline_data, every FPL call (fpl_phase1_model._http_get) is answered from
    tests/fixtures/offline/fpl (recorded 23 Dec 2026 16:38 UTC for OFFLINE_TEAMS; each GW's live points kept for the
    players those teams picked or transferred), and any other request fails. Gives the URLs it had no answer for.
    The top 1,000 is judged at the moment the data was saved (top1k.fresh hides a file once the next deadline has
    passed: by today's clock the saved GW16 file was old from GW17's deadline on 26 Dec)."""
    from datetime import datetime, timezone
    import requests
    import fpl_phase1_model as p1
    import top1k
    monkeypatch.setenv("FPL_DATA_DIR", str(offline_data))
    saved_at = datetime(2026, 12, 23, 16, 34, tzinfo=timezone.utc)
    real_fresh = top1k.fresh
    monkeypatch.setattr(top1k, "fresh", lambda data, bootstrap, now: real_fresh(data, bootstrap, saved_at))
    missed: list = []

    def answer(url: str, timeout: float) -> requests.Response:
        key = re.sub(r"[^A-Za-z0-9_.-]", "__", url.split("/api/", 1)[-1].strip("/"))
        f = OFFLINE / "fpl" / f"{key}.json.gz"
        if not f.exists():
            missed.append(url)
            raise requests.ConnectionError(f"offline: no recorded answer for {url}")
        rec = json.loads(gzip.decompress(f.read_bytes()))
        r = requests.models.Response()
        r.status_code, r._content, r.url, r.encoding = rec["status"], rec["body"].encode("utf-8"), url, "utf-8"
        return r

    def no_network(self, method, url, *a, **k):
        missed.append(url)
        raise requests.ConnectionError(f"offline: {url}")
    monkeypatch.setattr(p1, "_http_get", answer)
    monkeypatch.setattr(requests.sessions.Session, "request", no_network)
    return missed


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
