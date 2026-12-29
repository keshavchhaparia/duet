"""Values compared by what they say, in any script (duet/flows/text.py)."""

import pytest

from duet.flows.text import letters, norm, says


@pytest.mark.parametrize("a, b", [("राम", "रीम"), ("محمد", "أحمد"), ("José", "Jos"), ("李伟", "王芳"), ("A1", "A2")])
def test_different_names_are_different(a, b):
    assert norm(a) != norm(b) and letters(a) != letters(b)


@pytest.mark.parametrize("a, b", [("Check-up", "checkup"), ("Jose\u0301", "jos\u00e9"), ("राम जी", "रामजी"), ("A.B@X.example", "a.b@x.example")])
def test_spacing_case_and_punctuation_do_not_count(a, b):
    assert norm(a) == norm(b)


def test_nothing_is_nothing():
    assert norm(None) == norm(" - ") == ""


@pytest.mark.parametrize("part, is_said", [("Camera, until JUNE 15.", True), ("until June 1", False), ("ok", False), ("", False), ("June camera", False)])
def test_a_part_is_whole_words_in_their_order(part, is_said):
    assert says("Book camera: until June 15. Shall I go ahead?", part) == is_said


def test_a_part_in_hindi():
    assert says("कैमरा बुक करें: 15 जून तक। आगे बढ़ूँ?", "15 जून तक") and not says("कैमरा बुक करें: 15 जून तक।", "15 जन तक")
