"""Club shirts: a simple shirt icon in each club's colours, by FPL club code (bootstrap teams[].code, the
same every season). Colours only, no crests. A club not in the map gets the neutral grey shirt."""
from __future__ import annotations

from dataclasses import dataclass
from html import escape


@dataclass(frozen=True)
class Shirt:
    body: str       # the shirt's main colour
    sleeves: str    # its sleeves
    trim: str       # collar and cuffs


# Home shirts by FPL club code (2026/27's 20 clubs, then clubs that come and go)
SHIRTS = {
    3: Shirt("#EF0107", "#FFFFFF", "#FFFFFF"),     # Arsenal
    7: Shirt("#670E36", "#95BFE5", "#95BFE5"),     # Aston Villa
    91: Shirt("#DA291C", "#111111", "#111111"),    # Bournemouth
    94: Shirt("#E30613", "#E30613", "#FFFFFF"),    # Brentford
    36: Shirt("#0057B8", "#FFFFFF", "#FFFFFF"),    # Brighton
    8: Shirt("#034694", "#034694", "#FFFFFF"),     # Chelsea
    9: Shirt("#6BB3E6", "#6BB3E6", "#FFFFFF"),     # Coventry City
    31: Shirt("#1B458F", "#C4122E", "#C4122E"),    # Crystal Palace
    11: Shirt("#003399", "#003399", "#FFFFFF"),    # Everton
    54: Shirt("#FFFFFF", "#FFFFFF", "#111111"),    # Fulham
    88: Shirt("#F5A12D", "#111111", "#111111"),    # Hull City
    40: Shirt("#0044A9", "#FFFFFF", "#FFFFFF"),    # Ipswich Town
    2: Shirt("#FFFFFF", "#FFFFFF", "#1D428A"),     # Leeds
    14: Shirt("#C8102E", "#C8102E", "#FFFFFF"),    # Liverpool
    43: Shirt("#6CABDD", "#6CABDD", "#FFFFFF"),    # Man City
    1: Shirt("#DA291C", "#DA291C", "#111111"),     # Man Utd
    4: Shirt("#241F20", "#FFFFFF", "#FFFFFF"),     # Newcastle
    17: Shirt("#DD0000", "#DD0000", "#FFFFFF"),    # Nott'm Forest
    6: Shirt("#FFFFFF", "#FFFFFF", "#132257"),     # Spurs
    56: Shirt("#EB172B", "#FFFFFF", "#FFFFFF"),    # Sunderland
    21: Shirt("#7A263A", "#1BB1E7", "#1BB1E7"),    # West Ham
    39: Shirt("#FDB913", "#FDB913", "#111111"),    # Wolves
    90: Shirt("#6C1D45", "#99D6EA", "#99D6EA"),    # Burnley
    13: Shirt("#003090", "#003090", "#FFFFFF"),    # Leicester
    20: Shirt("#D71920", "#FFFFFF", "#FFFFFF"),    # Southampton
}
NEUTRAL = Shirt("#8A94A6", "#8A94A6", "#C9D1DE")   # a club the map doesn't have


def shirt_for(club_code) -> Shirt:
    """The club's shirt colours, or the neutral grey shirt."""
    try:
        return SHIRTS.get(int(club_code), NEUTRAL)
    except (TypeError, ValueError):
        return NEUTRAL


def shirt_svg(club_code, size: int = 32, label: str = "") -> str:
    """A shirt icon in the club's colours as inline SVG (one line, safe for st.markdown); decorative unless
    given a label."""
    s = shirt_for(club_code)
    aria = f"role='img' aria-label='{escape(label)}'" if label else "aria-hidden='true'"
    return (f"<svg class='fl-shirt' width='{int(size)}' height='{int(size)}' viewBox='0 0 32 32' {aria}>"
            f"<path d='M10 5 L3.5 9 L6 14.5 L10 12.5 Z M22 5 L28.5 9 L26 14.5 L22 12.5 Z' fill='{s.sleeves}' "
            f"stroke='rgba(0,0,0,0.35)' stroke-width='0.8'/>"
            f"<path d='M10 5 L13 3.5 Q16 7 19 3.5 L22 5 L22 29 L10 29 Z' fill='{s.body}' "
            f"stroke='rgba(0,0,0,0.35)' stroke-width='0.8'/>"
            f"<path d='M13 3.5 Q16 7 19 3.5' fill='none' stroke='{s.trim}' stroke-width='1.4'/></svg>")


def shirt_data_uri(club_code) -> str:
    """The shirt as a data: URL, for a CSS background (the pitch's player buttons)."""
    from urllib.parse import quote
    return "data:image/svg+xml;charset=utf-8," + quote(shirt_svg(club_code).replace("class='fl-shirt' ", "")
                                                       .replace("<svg ", "<svg xmlns='http://www.w3.org/2000/svg' ", 1))
