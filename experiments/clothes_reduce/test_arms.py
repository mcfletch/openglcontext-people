import arms
import numpy as np
import pytest

SKIN, CLOTH = (200, 150, 130), (40, 70, 140)


class Camera:
    """Maps x to pixel columns 100 + 500 x and y to row 300 - 500 y."""

    def project(self, P):
        return np.stack([100 + 500 * P[:, 0], 300 - 500 * P[:, 1]], 1)


def arm_and_photo(covered_to):
    """An arm of 100 vertices from x = 0.1 (shoulder) to 1.0 (hand), a photograph whose arm is cloth out to ``covered_to`` of its length and skin beyond."""
    x = np.linspace(0.1, 1.0, 100)
    P = np.stack([x, np.zeros(100), np.zeros(100)], 1)
    pix = np.zeros((600, 700, 3), np.float32)
    pix[:] = (235, 235, 235)
    edge = 100 + 500 * (0.1 + 0.9 * covered_to)
    pix[280:320, 140 : int(edge)] = CLOTH
    pix[280:320, int(edge) : 620] = SKIN
    return P, np.arange(100), pix


@pytest.mark.parametrize('covered_to', [0.0, 0.3, 0.6, 0.9])
def test_the_covered_length_is_where_the_skin_starts(covered_to):
    P, indices, pix = arm_and_photo(covered_to)
    found = arms.covered(P, indices, Camera(), pix)
    assert found['length'] == pytest.approx(covered_to, abs=0.11)


def test_the_lab_of_white_and_black():
    assert arms.to_lab([255, 255, 255])[0] == pytest.approx(100, abs=0.1)
    assert arms.to_lab([0, 0, 0])[0] == pytest.approx(0, abs=0.1)


def test_a_hand_that_is_not_skin_coloured_says_nothing_about_the_arm():
    P, indices, pix = arm_and_photo(0.3)
    pix[270:330, 560:700] = (225, 225, 220)  # the hand pixels are cream cloth, not skin
    with pytest.raises(arms.Unreadable, match='skin colour'):
        arms.covered(P, indices, Camera(), pix)


def test_an_arm_that_does_not_land_on_the_person_says_nothing():
    P, indices, pix = arm_and_photo(0.3)
    mask = np.zeros(pix.shape[:2], bool)
    with pytest.raises(arms.Unreadable, match='lands on the person'):
        arms.covered(P, indices, Camera(), pix, mask=mask)


def test_a_patch_of_skin_colour_on_the_sleeve_does_not_end_it():
    P, indices, pix = arm_and_photo(0.7)
    pix[280:320, 250:300] = SKIN  # one tenth of the arm
    assert arms.covered(P, indices, Camera(), pix)['length'] == pytest.approx(0.7, abs=0.11)


def test_dark_skin_with_a_light_palm_counts_as_skin_along_the_arm():
    P, indices, pix = arm_and_photo(0.0)
    pix[280:320, 140:560] = (110, 70, 55)
    pix[280:320, 560:620] = (170, 120, 100)  # forearm and a paler hand
    assert arms.covered(P, indices, Camera(), pix)['length'] == pytest.approx(0.0, abs=0.01)


def test_only_the_vertices_that_land_on_the_person_are_read():
    P, indices, pix = arm_and_photo(0.5)
    mask = np.ones(pix.shape[:2], bool)
    mask[:, 300:340] = False                                      # the person's mask has a gap where the arm projects
    found = arms.covered(P, indices, Camera(), pix, mask=mask)
    assert found['length'] == pytest.approx(0.5, abs=0.11)
