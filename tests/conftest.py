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
