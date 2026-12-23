"""The app's sections, their URLs and views (step B navigation, 20 Dec 2026): pure lookups, no Streamlit.

Five tabs on every screen (Home, Transfers, Chips, Players, More); Season, Settings and the AI Analyst
sit under More. Players has two views (Players, Fixtures), chosen with a switch and kept in the URL
(?view=); Home holds My Squad's sections (step C). Each section/view runs one block of fpl_dashboard.py's page code, named by PAGE_OF.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

APP_NAME = "FPL Analytics"     # the app's name wherever it shows: browser tab, top bar, entry screen, page foot


@dataclass(frozen=True)
class Section:
    key: str        # the URL path (/transfers); "home" is the app's root URL
    title: str      # the tab's label
    icon: str       # Streamlit material icon
    in_bar: bool    # one of the five tabs; the others sit under More


SECTIONS = (
    Section("home", "Home", ":material/home:", True),
    Section("transfers", "Transfers", ":material/swap_horiz:", True),
    Section("chips", "Chips", ":material/style:", True),
    Section("players", "Players", ":material/groups:", True),
    Section("more", "More", ":material/menu:", True),
    Section("season", "Season", ":material/insights:", False),
    Section("settings", "Settings", ":material/settings:", False),
    Section("analyst", "AI Analyst", ":material/forum:", False),
)
SECTION = {s.key: s for s in SECTIONS}
MORE_ITEMS = ("season", "settings", "analyst")          # under More, in this order
VIEWS = {"players": (("players", "Players"), ("fixtures", "Fixtures"), ("news", "News"))}
LINKED_VIEWS = {"players": ("player",)}     # views a link opens (a player's page: ?view=player&player=ID), not in the switch
# The page code each section and view runs (fpl_dashboard.py's page names).
PAGE_OF = {("home", None): "Home",
           ("transfers", None): "Transfer Planner", ("chips", None): "Use Chips",
           ("players", "players"): "Scout", ("players", "fixtures"): "Fixture Planner", ("players", "news"): "News",
           ("players", "player"): "Player",
           ("more", None): "More", ("season", None): "Season Tracker", ("settings", None): "Settings",
           ("analyst", None): "AI Analyst"}
WHERE = {page: key for key, page in PAGE_OF.items()}    # page name -> (section, view)
WHERE["My Squad"] = ("home", None)                       # My Squad's sections are on Home (step C)


def view_of(section: str, requested: str | None) -> str | None:
    """The view a section shows: the one asked for (?view=) when the section has it (in its switch or opened by a
    link), else its first; None for a section without views."""
    views = VIEWS.get(section)
    if not views:
        return None
    keys = [k for k, _ in views] + list(LINKED_VIEWS.get(section, ()))
    return requested if requested in keys else keys[0]


def page_of(section: str, view: str | None) -> str:
    """The page code for a section and view (Home's first view for anything unknown)."""
    return PAGE_OF.get((section, view_of(section, view)), "Home")


def unknown_page(asked_hash: str | None, asked_name: str | None, pages: dict[str, str]) -> bool:
    """Whether the browser asked for a page the app doesn't have (/nonexistent): Streamlit then runs Home, and the
    new URL it writes drops the query string, the team with it (audit A6-04). asked_hash and asked_name: what the
    browser asked for, a page's hash (a link in the app) or its URL path (an address typed or opened); pages:
    {hash: URL path} of the app's pages (Home's path is "")."""
    if asked_hash:
        return asked_hash not in pages
    return bool(asked_name) and asked_name not in pages.values()


def player_page_params(player_id: int) -> dict[str, str]:
    """The URL's view and player for a player's page under Players (the team's ID goes with them, as everywhere)."""
    return {"view": "player", "player": str(int(player_id))}


def picked_row(selection) -> int | None:
    """The row a table's tap picked: st.dataframe's selection ({"cells": [(row, column)], "rows": [row]}), the
    first picked cell's row, else the first picked row; None when nothing is picked."""
    sel = selection or {}
    cells, rows = list(sel.get("cells") or []), list(sel.get("rows") or [])
    if cells:
        return int(cells[0][0])
    return int(rows[0]) if rows else None


def bar_tab(section: str) -> str:
    """The tab lit in the bar for a section: its own, or More for the pages under More."""
    return section if section in SECTION and SECTION[section].in_bar else "more"


def more_items(analyst_ready: bool) -> list[str]:
    """The pages under More; the AI Analyst only when its key is set."""
    return [k for k in MORE_ITEMS if k != "analyst" or analyst_ready]


LAPTOP_GEAR = "settings"     # on laptops Settings is the gear at the bar's right end, after the team's name; not a tab


def laptop_tabs(analyst_ready: bool) -> list[str]:
    """The laptop's top bar: the tabs, with More's pages as tabs of their own (no menu to open), Settings aside (it's
    the gear, LAPTOP_GEAR)."""
    return [s.key for s in SECTIONS if s.in_bar and s.key != "more"] + [
        k for k in more_items(analyst_ready) if k != LAPTOP_GEAR]


CLOUD_HOST_SUFFIX = ".streamlit.app"   # Streamlit Community Cloud's apps: its badge and the owner's avatar sit fixed
                                       # over the page's foot (audit A9-01)


def on_streamlit_cloud(address: str | None) -> bool:
    """Whether Streamlit Community Cloud serves the app, from the app's own address (st.context.url or its Host
    header): a host under .streamlit.app. Local (localhost, an IP) and any other host: False."""
    host = str(address or "").strip().lower().split("://", 1)[-1].split("/", 1)[0].split(":", 1)[0]
    return host.endswith(CLOUD_HOST_SUFFIX) and len(host) > len(CLOUD_HOST_SUFFIX)


FPL_ENTRY_LINK = re.compile(r"/entry/(\d+)")    # fantasy.premierleague.com/entry/<ID>/event/16


def team_id_from_text(text: str | None) -> int | None:
    """A team ID typed or pasted, in the URL's ?team_id= too: the number after /entry/ in an FPL link, else a run of
    digits (spaces around it ignored); None for anything else ('-5', '5x', '5 5': never another team's number) or
    no positive number."""
    s = str(text or "").strip()
    m = FPL_ENTRY_LINK.search(s)
    digits = m.group(1) if m else (s if s.isdigit() and s.isascii() else "")
    return int(digits) if digits and int(digits) > 0 else None
