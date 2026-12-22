"""The Players page's name search (player_search): case, accents and typos forgiven, and the closest names offered
when nobody's name has the typed words. No network: hand-built names."""
import player_search as ps

NAMES = {    # player id: [FPL short name, full name]
    1: ["Haaland", "Erling Haaland"],
    2: ["Ødegaard", "Martin Ødegaard"],
    3: ["Gyökeres", "Viktor Gyökeres"],
    4: ["Allan", "Allan Marques Loureiro"],
    5: ["O'Riley", "Matt O'Riley"],
    6: ["Saka", "Bukayo Saka"],
    7: ["Wan-Bissaka", "Aaron Wan-Bissaka"],
}


def test_case_doesnt_matter():
    assert ps.search("HAALAND", NAMES) == ([1], False)
    assert ps.search("haaland", NAMES) == ([1], False)


def test_accents_dont_matter():
    assert ps.search("Odegaard", NAMES) == ([2], False)       # Ø has no accent to strip: folded by hand
    assert ps.search("gyokeres", NAMES) == ([3], False)
    assert ps.search("oriley", NAMES) == ([5], False)         # nor do spaces and punctuation


def test_part_of_a_name_finds_everyone_who_has_it():
    assert ps.search("saka", NAMES) == ([6, 7], False)
    assert ps.search("erling haa", NAMES) == ([1], False)     # every typed word, in one of his names


def test_a_typo_finds_the_player_and_says_who_it_found():
    found, close = ps.search("Halland", NAMES)
    assert (found, close) == ([1], True)                      # not Allan: two slips away in seven letters
    assert ps.no_match_text("Halland", [NAMES[p][0] for p in found]) == "No player called Halland. Did you mean Haaland?"


def test_nothing_close_says_so_plainly():
    assert ps.search("Xyzzy", NAMES) == ([], True)
    assert ps.no_match_text("Xyzzy ", []) == "No player called Xyzzy."
    assert ps.no_match_text("Sak", ["Saka", "Sako", "Saka"]) == "No player called Sak. Did you mean Saka or Sako?"


def test_edits_count_slips():
    assert ps.edits("halland", "haaland") == 1
    assert ps.edits("haalnad", "haaland") == 1                # two letters swapped is one slip
    assert ps.edits("kitten", "sitting") == 3
