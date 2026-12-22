"""The Players page's name search, forgiving case, accents and typos (standard library only). Pure: the page calls
these and renders.

  search(query, names)          the players a search finds: every typed word in one of their names ("Odegaard" finds
                                Ødegaard, "haa" finds Haaland); with none, the closest names ("Halland": Haaland)
  no_match_text(query, close)   the line the page shows when it fell back to the closest names, or found none
"""
from __future__ import annotations

import re
import unicodedata

CLOSE_CUTOFF = 0.75   # a name word this close to a typed word is a typo of it: 1 - edits / the longer word's letters,
                      # so one slip in 4+ letters counts ("halland"/"haaland" 0.86), two in 7 don't ("allan" 0.71)
CLOSE_MIN_LEN = 3     # typed words shorter than this aren't matched as typos (two letters are close to too many names)
CLOSE_MAX = 3         # the closest names shown, and offered in the "Did you mean" line
# letters Unicode doesn't split into a base letter and an accent (after lowercasing): FPL names use the first four
FOLD_LETTERS = str.maketrans({"ø": "o", "ß": "ss", "đ": "d", "ı": "i", "æ": "ae", "œ": "oe", "ł": "l"})


def fold(text: str) -> str:
    """Lowercase, accents off: 'Ødegaard' -> 'odegaard', 'Gyökeres' -> 'gyokeres', 'Groß' -> 'gross'."""
    split = unicodedata.normalize("NFKD", str(text).lower().translate(FOLD_LETTERS))
    return "".join(c for c in split if not unicodedata.combining(c))


def _words(text: str) -> list[str]:
    """The folded words of a name or a search: letters and digits only ("O'Riley" -> ['o', 'riley'])."""
    return re.findall(r"[a-z0-9]+", fold(text))


def _found(word: str, name: str) -> bool:
    """The typed word is part of the name, case, accents, spaces and punctuation aside ('oriley' in "O'Riley")."""
    return word in "".join(_words(name))


def edits(a: str, b: str) -> int:
    """The fewest slips that turn a into b: a letter added, dropped or changed, or two next to each other swapped
    (Damerau-Levenshtein, optimal string alignment)."""
    before, prev = [], list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], before[j - 2] + 1)
        before, prev = prev, cur
    return prev[-1]


def _closeness(words: list[str], names: list[str]) -> float:
    """How close a search is to one player's names: each typed word's best match against a word of his names (or a
    name run together), 1 - edits / the longer word's letters; the worst of those. 0 when a typed word is too short."""
    if not words or min(len(w) for w in words) < CLOSE_MIN_LEN:
        return 0.0
    candidates = [w for n in names for w in [*_words(n), "".join(_words(n))]]
    return min(max((1 - edits(w, c) / max(len(w), len(c)) for c in candidates), default=0.0) for w in words)


def search(query: str, names: dict[int, list[str]]) -> tuple[list[int], bool]:
    """(the players found, True when they are only the closest names). A player is found when every typed word is
    part of one of his names (names: {player id: [his FPL short name, his full name, ...]}), case and accents aside.
    When nobody is, the CLOSE_MAX closest players at CLOSE_CUTOFF or above are returned instead, closest first: a
    typo still finds him ("Halland" finds Haaland). An empty search finds everyone."""
    words = _words(query)
    if not words:
        return list(names), False
    found = [pid for pid, ns in names.items() if all(any(_found(w, n) for n in ns) for w in words)]
    if found:
        return found, False
    scored = sorted(((_closeness(words, ns), pid) for pid, ns in names.items()), key=lambda s: -s[0])
    return [pid for score, pid in scored[:CLOSE_MAX] if score >= CLOSE_CUTOFF], True


def _either(names: list[str]) -> str:
    """'A', 'A or B', 'A, B or C'."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}"


def no_match_text(query: str, close_names: list[str]) -> str:
    """The line under the search when nobody's name has the typed words: 'No player called Halland. Did you mean
    Haaland?' (close_names: FPL short names of the closest players, closest first), or 'No player called Xyz.'"""
    shown = list(dict.fromkeys(close_names))     # two players with one short name: named once
    return f"No player called {query.strip()}." + (f" Did you mean {_either(shown)}?" if shown else "")
