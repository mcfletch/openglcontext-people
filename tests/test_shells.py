"""Garments made from the surface of the body: panels hung in front of it, and the straps that hold them."""

import numpy as np
import pytest

from openglcontext_people.bodyshape import Macros
from openglcontext_people.shells import front_panel, ring_path
from openglcontext_people.tailoring import closest_triangles, surface_z

ROWS = [(1.30, 0.13), (1.10, 0.15), (0.90, 0.19), (0.50, 0.22)]


@pytest.fixture
def body(figure):
    return figure.skin_garment('body')


def distance_to_body(figure, body, garment, positions):
    surface = body.fit(positions)
    points = garment.fit(positions)
    chosen, weights = closest_triangles(points, surface, body.mesh.base_triangles)
    touch = (surface[body.mesh.base_triangles[chosen]] * weights[:, :, None]).sum(axis=1)
    return np.linalg.norm(points - touch, axis=1)


def test_a_panel_has_a_grid_of_vertices_and_two_triangles_a_cell(figure, body):
    panel = front_panel(body, figure.neutral(), ROWS, rows=10, columns=7, name='panel')
    assert len(panel.anchors) == 70
    assert len(panel.mesh.triangles) == 2 * 9 * 6
    assert panel.mesh.triangles.max() < len(panel.mesh.source)
    assert panel.texture is None and not panel.skin and panel.slot == 'over'


def test_a_panels_picture_coordinates_cover_it_once_and_a_texture_can_be_laid_on(figure, body):
    panel = front_panel(body, figure.neutral(), ROWS, rows=10, columns=7, name='panel')
    uv = panel.mesh.texcoords
    assert uv.min() >= 0.0 and uv.max() <= 1.0 and np.ptp(uv[:, 0]) > 0.2 and np.ptp(uv[:, 1]) > 0.2


def test_a_panel_hangs_in_front_of_the_body_and_faces_out(figure, body):
    neutral = figure.neutral()
    panel = front_panel(body, neutral, ROWS, rows=12, columns=7, name='panel', thickness=0.012)
    fitted = panel.fit(neutral)
    corners = fitted[panel.mesh.base_triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    assert (normals[:, 2] > 0).all()
    assert fitted[:, 2].min() > -0.05 and (fitted[:, 1].min() > ROWS[-1][0] - 0.01)


def test_a_panel_stands_off_the_body_by_its_thickness_where_it_lies_on_it(figure, body):
    neutral = figure.neutral()
    panel = front_panel(
        body, neutral, ROWS, rows=12, columns=7, name='panel', thickness=0.012, hang=(0.0, 0.0)
    )
    near = distance_to_body(figure, body, panel, neutral)
    assert np.median(near) == pytest.approx(0.012, abs=0.004)


def test_a_panel_follows_another_body_and_keeps_its_distance_from_it(figure, body):
    neutral = figure.neutral()
    panel = front_panel(
        body, neutral, ROWS, rows=12, columns=7, name='panel', thickness=0.012, hang=(0.0, 0.0)
    )
    for macros in (Macros(gender=1.0, weight=0.9), Macros(gender=0.0, height=0.2, weight=0.1)):
        positions = figure.shaper.shape(macros)
        assert np.median(distance_to_body(figure, body, panel, positions)) < 0.03


def test_a_panel_hangs_straight_below_the_hips_in_front_of_both_legs(figure, body):
    neutral = figure.neutral()
    hung = front_panel(body, neutral, ROWS, rows=14, columns=7, name='hung', thickness=0.01, hang=(1.0, 0.8))
    fitted = hung.fit(neutral)
    lowest = fitted[fitted[:, 1] < 0.6]
    assert np.ptp(lowest[:, 2]) < 0.03


def test_a_ring_path_goes_round_the_body_at_a_height_outside_its_surface(figure, body):
    neutral = figure.neutral()
    ring = ring_path(body.fit(neutral), 1.05, offset=0.012, torso=0.25)
    assert len(ring) >= 12 and np.allclose(ring[0], ring[-1])
    assert np.allclose(ring[:, 1], 1.05, atol=0.02)
    assert ring[:, 0].min() < -0.1 and ring[:, 0].max() > 0.1 and ring[:, 2].min() < 0.0 < ring[:, 2].max()


def test_a_panel_stands_clear_of_the_garments_worn_under_it(figure, body):
    neutral = figure.neutral()
    if not figure.pack.has('clothes/toigo_long_full_skirt/toigo_long_full_skirt.mhclo'):
        pytest.skip('the skirt is not installed')
    from openglcontext_people.wardrobe import RECIPES

    skirt = RECIPES['skirt_wool_woad'].build(figure.pack, neutral)[0]
    bare = front_panel(body, neutral, ROWS, rows=14, columns=7, name='bare', thickness=0.012)
    over = front_panel(body, neutral, ROWS, rows=14, columns=7, name='over', thickness=0.012, under=[skirt])
    fitted = skirt.fit(neutral)
    z_under = surface_z(fitted, skirt.mesh.base_triangles, over.fit(neutral)[:, [0, 1]])
    z_over = over.fit(neutral)[:, 2]
    covered = ~np.isnan(z_under)
    assert covered.sum() > 20
    assert (z_over[covered] >= z_under[covered] + 0.009).all()
    # Nowhere is the panel over the skirt behind the bare one but at an edge row where the body has a gap.
    assert (over.fit(neutral)[:, 2] >= bare.fit(neutral)[:, 2] - 1e-9).mean() > 0.95


def test_a_panel_under_nothing_is_the_same_as_one_with_no_underlay(figure, body):
    neutral = figure.neutral()
    one = front_panel(body, neutral, ROWS, rows=8, columns=5, name='a')
    two = front_panel(body, neutral, ROWS, rows=8, columns=5, name='a', under=[])
    np.testing.assert_allclose(one.fit(neutral), two.fit(neutral))


def test_a_panel_stands_clear_of_folds_that_fall_between_its_vertices(figure, body):
    """The cloth under a panel can ripple between two of the panel's vertices: the panel clears the ripple too."""
    neutral = figure.neutral()
    if not figure.pack.has('clothes/toigo_long_full_skirt/toigo_long_full_skirt.mhclo'):
        pytest.skip('the skirt is not installed')
    from openglcontext_people.wardrobe import RECIPES

    skirt = RECIPES['skirt_wool_woad'].build(figure.pack, neutral)[0]
    panel = front_panel(body, neutral, ROWS, rows=8, columns=5, name='coarse', thickness=0.005, under=[skirt])
    fitted = panel.fit(neutral)
    # Sample the panel's quads in between its vertices and compare with the skirt there.
    corners = fitted[panel.mesh.base_triangles]
    middles = corners.mean(axis=1)
    z_under = surface_z(skirt.fit(neutral), skirt.mesh.base_triangles, middles[:, :2])
    seen = ~np.isnan(z_under)
    assert seen.sum() > 10
    assert (middles[seen, 2] >= z_under[seen] - 0.002).all()


def test_a_panel_that_hangs_reaches_the_hem_it_was_asked_for(figure, body):
    neutral = figure.neutral()
    panel = front_panel(body, neutral, ROWS, rows=12, columns=7, name='panel', hang=(1.0, 0.7))
    assert panel.fit(neutral)[:, 1].min() == pytest.approx(ROWS[-1][0], abs=0.01)


def _bone_shares(figure, panel, *names):
    """The share of each vertex of the panel that moves with the bones called ``names``."""
    blended = (figure.weights[panel.anchors] * panel.weights[:, :, None]).sum(axis=1)
    return blended[:, [list(figure.rig.names).index(name) for name in names]].sum(axis=1)


def test_a_panel_hangs_from_the_hips_and_below_that_moves_with_the_legs_changing_across_the_middle(
    figure, body
):
    neutral = figure.neutral()
    panel = front_panel(body, neutral, ROWS, rows=14, columns=7, name='hung', thickness=0.01, hang=(1.0, 0.8))
    fitted = panel.fit(neutral)
    left = _bone_shares(figure, panel, 'leftUpperLeg', 'leftLowerLeg')
    right = _bone_shares(figure, panel, 'rightUpperLeg', 'rightLowerLeg')
    hem = fitted[:, 1] < fitted[:, 1].min() + 0.01
    middle = hem & (np.abs(fitted[:, 0]) < 0.01)
    outer = hem & (np.abs(fitted[:, 0]) > 0.5 * np.abs(fitted[hem, 0]).max())
    assert middle.any() and outer.any()
    # At the middle of the hem both legs take a share, on the outside the nearer one takes most of it.
    assert (left[middle] > 0.2).all() and (right[middle] > 0.2).all()
    side = np.sign(fitted[:, 0])
    assert (
        np.where(side[outer] > 0, left[outer], right[outer])
        > np.where(side[outer] > 0, right[outer], left[outer])
    ).all()
    top = fitted[:, 1] > fitted[:, 1].max() - 0.01
    assert (left[top] + right[top]).max() < 0.3


def test_a_panel_is_drawn_from_both_sides(figure, body):
    panel = front_panel(body, figure.neutral(), ROWS, rows=10, columns=7, name='panel')
    assert panel.double_sided
    assert not body.double_sided
