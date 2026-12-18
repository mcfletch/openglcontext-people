"""Level-of-detail budgets: sharing a triangle total between parts, and reducing a garment to its share."""

import numpy as np
import pytest

from openglcontext_people.bodyshape import Macros
from openglcontext_people.lod import LEVELS, allocate, reduce_garment, surface_area
from openglcontext_people.tailoring import closest_triangles
from openglcontext_people.wardrobe import neutral_body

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
    from openglcontext_people.clothing import Garment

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


# -- focus --------------------------------------------------------------------
from openglcontext_people.lod import Focus  # noqa: E402 - the focus tests follow the reduction tests


def test_a_focus_warp_is_undone_exactly_by_its_inverse():
    focus = Focus(np.array([0.1, 1.6, 0.05]))
    points = np.random.default_rng(2).normal(0.0, 0.4, (200, 3)) + np.array([0.0, 1.2, 0.0])
    np.testing.assert_allclose(focus.unwarp(focus.warp(points)), points, atol=1e-9)


def test_a_focus_warp_magnifies_near_the_centre_and_leaves_far_points_a_fixed_shift_apart():
    focus = Focus(np.zeros(3), gain=3.0, inner=0.1, outer=0.2)
    near = focus.warp(np.array([[0.05, 0.0, 0.0]]))[0, 0]
    assert near == pytest.approx(0.15)
    far_a, far_b = focus.warp(np.array([[1.0, 0.0, 0.0], [1.1, 0.0, 0.0]]))[:, 0]
    assert far_b - far_a == pytest.approx(0.1)


def test_a_focus_warp_keeps_distant_points_in_order():
    focus = Focus(np.zeros(3))
    radii = np.linspace(0.0, 2.0, 400)
    warped = np.linalg.norm(focus.warp(np.column_stack([radii, 0 * radii, 0 * radii])), axis=1)
    assert (np.diff(warped) > 0).all()


def head_error(figure_mesh_fitted, reduced_fitted, reduced, original, neutral, centre, radius):
    """The largest distance from the reduced mesh's vertices near ``centre`` to the original's surface."""
    from openglcontext_people.tailoring import closest_triangles

    points = reduced_fitted[np.unique(reduced.mesh.base_triangles)]
    points = points[np.linalg.norm(points - centre, axis=1) < radius]
    chosen, weights = closest_triangles(points, figure_mesh_fitted, original.mesh.base_triangles)
    touch = (figure_mesh_fitted[original.mesh.base_triangles[chosen]] * weights[:, :, None]).sum(axis=1)
    return float(np.percentile(np.linalg.norm(points - touch, axis=1), 90))


def test_a_focused_reduction_keeps_the_face_closer_to_the_original_than_an_even_one(figure):
    body = figure.skin_garment('body')
    neutral = figure.neutral()
    eyes = figure.pieces('eyes', 'brown')[0].fit(neutral).mean(axis=0)
    centre = eyes + np.array([0.0, 0.0, -0.04])
    fitted = body.fit(neutral)
    even = reduce_garment(body, neutral, 600)
    focused = reduce_garment(body, neutral, 600, focus=Focus(centre))
    e_even = head_error(fitted, even.fit(neutral), even, body, neutral, centre, 0.11)
    e_focus = head_error(fitted, focused.fit(neutral), focused, body, neutral, centre, 0.11)
    assert e_focus < 0.6 * e_even
    assert abs(len(focused.mesh.triangles) - 600) < 60
