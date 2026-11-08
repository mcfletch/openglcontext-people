"""Level-of-detail budgets: sharing a triangle total between parts, and reducing a garment to its share."""

import numpy as np
import pytest

from opengl_people.bodyshape import Macros
from opengl_people.lod import LEVELS, allocate, reduce_garment, surface_area
from opengl_people.tailoring import closest_triangles
from opengl_people.wardrobe import neutral_body

BASE = 'madmanny_tight_leather_boots'


def test_allocate_shares_a_total_in_proportion_to_the_weights():
    shares = allocate({'a': 3000, 'b': 1000}, {'a': 10000, 'b': 10000}, total=2000)
    assert shares == {'a': 1500, 'b': 500}


def test_allocate_never_gives_a_part_more_than_it_has_and_hands_the_rest_on():
    shares = allocate({'a': 1.0, 'b': 1.0}, {'a': 100, 'b': 10000}, total=1000)
    assert shares['a'] == 100
    assert shares['b'] == 900


def test_allocate_gives_a_small_part_its_floor_and_takes_it_from_the_others():
    shares = allocate(
        {'big': 100.0, 'tiny': 0.01}, {'big': 5000, 'tiny': 5000}, total=1000, floors={'tiny': 40}
    )
    assert shares['tiny'] == 40
    assert shares['big'] == 960


def test_allocate_keeps_every_part_whole_when_the_total_is_more_than_they_have():
    assert allocate({'a': 1.0, 'b': 2.0}, {'a': 30, 'b': 50}, total=1000) == {'a': 30, 'b': 50}


def test_allocate_total_is_never_exceeded():
    weights = {name: float(i + 1) for i, name in enumerate('abcdefg')}
    counts = {name: 4000 + 300 * i for i, name in enumerate('abcdefg')}
    for total in (10000, 1000, 300):
        assert (
            sum(allocate(weights, counts, total=total, floors=dict.fromkeys(weights, 12)).values()) <= total
        )


def test_the_levels_are_total_triangle_budgets_for_a_whole_figure():
    assert LEVELS['high'] <= 10000
    assert LEVELS['medium'] <= 1000
    assert LEVELS['high'] > LEVELS['medium']


def distance_to_surface(points, positions, triangles):
    """How far each point is from the surface of the triangles over ``positions``."""
    chosen, weights = closest_triangles(points, positions, triangles)
    nearest = (positions[triangles[chosen]] * weights[:, :, None]).sum(axis=1)
    return np.linalg.norm(points - nearest, axis=1)


@pytest.fixture
def boot(pack, shaper):
    if not pack.has('clothes/%s/%s.mhclo' % (BASE, BASE)):
        pytest.skip('%s is in an archive that is not installed' % BASE)
    from opengl_people.clothing import Garment

    return Garment.load(pack, 'shoes', BASE)


def test_a_reduced_garment_has_about_the_triangles_asked_for_and_keeps_its_shape(boot, shaper):
    neutral = neutral_body(shaper)
    small = reduce_garment(boot, neutral, 300)
    assert 250 <= len(small.mesh.triangles) <= 320
    assert small.licence == boot.licence and small.author == boot.author and small.texture is boot.texture
    before, after = boot.fit(neutral), small.fit(neutral)
    assert after[:, 1].max() == pytest.approx(before[:, 1].max(), abs=0.01)
    assert distance_to_surface(after, before, boot.mesh.base_triangles).max() < 0.01


def test_a_reduced_garment_follows_another_body_as_the_original_does(boot, shaper):
    neutral = neutral_body(shaper)
    small = reduce_garment(boot, neutral, 300)
    other = shaper.shape(Macros(gender=1.0, height=0.9, weight=0.9))
    before, after = boot.fit(other), small.fit(other)
    assert distance_to_surface(after, before, boot.mesh.base_triangles).max() < 0.012


def test_a_garment_asked_for_more_than_it_has_is_returned_whole(boot, shaper):
    neutral = neutral_body(shaper)
    assert reduce_garment(boot, neutral, 10**6) is boot


def test_surface_area_of_a_garment_is_in_square_metres(boot, shaper):
    area = surface_area(boot.fit(neutral_body(shaper)), boot.mesh.base_triangles)
    assert 0.05 < area < 0.5
