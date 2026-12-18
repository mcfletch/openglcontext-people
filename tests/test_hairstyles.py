"""Hair made for the head: the head model, the geometry of cards and ropes, the picture and the styles."""

import numpy as np
import pytest

from openglcontext_people.bodyshape import Macros
from openglcontext_people.hair import (
    COLOURS,
    STYLES,
    Head,
    atlas,
    build_style,
    pushed_out,
    ribbon,
    rope,
)
from openglcontext_people.wardrobe import RECIPES, catalogue

DRESS = {'outfit': 'none', 'top': 'none', 'bottom': 'none', 'shoes': 'none', 'over': 'none', 'hat': 'none'}


@pytest.fixture
def body(figure):
    return figure.skin_garment('body')


def shaped_cap_gaps(figure, style, macros):
    """Distance of the cap's vertices from the nearest vertex of the body shaped by ``macros``."""
    figure.dress({**DRESS, 'hair': style})
    figure.reshape(macros, {})
    garment = figure.pieces('hair', style)[0]
    shaped = figure.positions
    cap = garment.fit(shaped)[: 1 + 7 * 28]
    surface = shaped[figure.shaper.base.groups['body'].source]
    surface = surface[surface[:, 1] > surface[:, 1].max() - 0.3]
    return np.linalg.norm(cap[:, None, :] - surface[None, :, :], axis=2).min(axis=1)


def test_the_head_is_a_skull_sized_ball_at_eye_level(figure, body):
    surface = body.fit(figure.neutral())
    head = Head.of(surface, body.mesh.base_triangles)
    top = surface[:, 1].max()
    assert 0.09 < top - head.centre[1] < 0.16
    radii = head.radius(Head.direction(np.radians([0, 45, 90, 135]), np.radians([0, 90, 180, 270])))
    assert ((radii > 0.07) & (radii < 0.16)).all()


def test_a_point_on_the_head_with_no_clearance_is_on_its_surface(figure, body):
    surface = body.fit(figure.neutral())
    head = Head.of(surface, body.mesh.base_triangles)
    points = head.point(np.radians([20.0, 60.0, 80.0]), np.radians([180.0, 90.0, 270.0]))
    vertices = head.corners.reshape(-1, 3)
    gaps = np.linalg.norm(points[:, None, :] - vertices[None, :, :], axis=2).min(axis=1)
    assert (gaps < 0.012).all()


def test_the_hairline_is_lowest_at_the_nape_and_highest_at_the_forehead():
    front, side, back = Head.hairline(np.array([0.0, np.pi / 2, np.pi]))
    assert front < side < back


@pytest.mark.parametrize('macros', [Macros(gender=0.0), Macros(gender=1.0), Macros(gender=0.0, age=0.3)])
def test_the_cap_lies_on_the_scalp_of_a_shaped_head_without_a_gap_or_a_hat_brim(figure, macros):
    gaps = shaped_cap_gaps(figure, 'flowing_brown', macros)
    assert np.percentile(gaps, 5) > 0.006
    assert np.median(gaps) < 0.016
    assert gaps.max() < 0.06


def test_a_ribbon_is_as_wide_as_asked_and_its_picture_runs_along_it():
    path = np.column_stack([np.zeros(5), np.linspace(1.0, 0.6, 5), np.zeros(5)])
    positions, triangles, uv = ribbon(path, np.full(5, 0.06), np.tile([0.0, 0.0, 1.0], (5, 1)), (0.1, 0.2))
    assert len(triangles) == 8 and triangles.max() == len(positions) - 1
    np.testing.assert_allclose(np.linalg.norm(positions[1::2] - positions[0::2], axis=1), 0.06)
    np.testing.assert_allclose(uv[0::2, 1], np.linspace(0, 1, 5))
    assert set(uv[:, 0]) == {0.1, 0.2}


def test_a_rope_repeats_its_seam_so_the_picture_does_not_smear_round_it():
    path = np.column_stack([np.zeros(6), np.linspace(1.0, 0.5, 6), np.zeros(6)])
    positions, triangles, uv = rope(path, np.full(6, 0.01), sides=5)
    assert len(positions) == 6 * 6 and len(triangles) == 5 * 5 * 2
    np.testing.assert_allclose(positions[0], positions[5], atol=1e-9)
    assert uv[0, 0] < uv[5, 0]
    assert (np.diff(uv[0::6, 1]) > 0).all()


def test_points_inside_the_body_are_pushed_out_to_the_clearance_and_others_stay():
    body = np.array([[0.0, 0.0, 0.0], [0.0, 0.01, 0.0]])
    moved = pushed_out(np.array([[0.002, 0.0, 0.0], [1.0, 1.0, 1.0]]), body, clearance=0.02)
    assert np.linalg.norm(moved[0] - body[0]) == pytest.approx(0.02, abs=1e-6) or (
        np.linalg.norm(moved[0] - body[1]) >= 0.02 - 1e-6
    )
    np.testing.assert_allclose(moved[1], [1.0, 1.0, 1.0])


def test_the_picture_has_locks_with_see_through_ends_and_an_opaque_cap_plait_and_tie():
    picture = np.asarray(atlas('brown'))
    assert picture.shape == (1024, 1024, 4)
    alpha = picture[..., 3]
    assert (alpha[:, :640] == 0).any() and (alpha[:, :640] == 255).any()
    assert (alpha[:, 640:] == 255).all()
    assert (alpha[-50:, :640] == 255).mean() > 0.9
    assert (alpha[:50, :640] == 0).mean() > 0.2


def test_each_colour_is_a_different_picture_close_to_its_colour():
    means = {name: np.asarray(atlas(name))[:, 640:896, :3].reshape(-1, 3).mean(axis=0) for name in COLOURS}
    assert len({tuple(np.round(m)) for m in means.values()}) == len(COLOURS)
    assert means['blonde'].mean() > means['brown'].mean() > means['black'].mean()


@pytest.mark.parametrize('style', sorted(STYLES))
def test_every_style_is_a_garment_of_a_few_thousand_triangles_in_the_hair_slot(figure, body, style):
    hair = build_style(style, 'brown', body, figure.neutral())
    assert hair.slot == 'hair' and hair.transparent and not hair.skin and not hair.reducible
    assert 300 < len(hair.mesh.triangles) < 2800
    assert hair.mesh.triangles.max() < len(hair.mesh.source)
    assert np.isfinite(hair.fit(figure.neutral())).all()
    assert hair.mesh.texcoords.min() >= 0.0


@pytest.mark.parametrize('style', sorted(STYLES))
def test_hair_is_bound_to_the_head_so_it_moves_with_it(figure, body, style):
    neutral = figure.neutral()
    hair = build_style(style, 'brown', body, neutral)
    top = neutral[:, 1].max()
    assert neutral[hair.anchors][:, :, 1].min() > top - 0.25


def test_long_hair_falls_below_the_shoulders_and_short_hair_does_not(figure, body):
    neutral = figure.neutral()
    low = {name: build_style(name, 'brown', body, neutral).fit(neutral)[:, 1].min() for name in STYLES}
    assert low['flowing_long'] < low['flowing'] < low['coiled_braids']
    assert low['plait'] < low['pigtails']


def test_the_styles_are_offered_in_every_colour_and_a_figure_wears_them_at_both_levels(figure):
    offered = catalogue(figure.pack)['hair']
    assert all('%s_%s' % (style, colour) in offered for style in STYLES for colour in COLOURS)
    assert all(isinstance(RECIPES['%s_brown' % style].build, object) for style in STYLES)
    for level in ('high', 'medium'):
        figure.dress({**DRESS, 'hair': 'pigtails_red'}, level=level)
        assert len(figure.parts)


@pytest.mark.parametrize('macros', [Macros(gender=0.0), Macros(gender=1.0), Macros(gender=0.0, age=0.3)])
def test_no_vertex_of_the_cap_is_inside_the_skull_of_the_head_it_is_worn_on(figure, macros):
    figure.dress({**DRESS, 'hair': 'plait_brown'})
    figure.reshape(macros, {})
    cap = figure.pieces('hair', 'plait_brown')[0].fit(figure.positions)[: 1 + 7 * 28]
    body = figure.skin_garment('body')
    head = Head.of(figure.positions, body.mesh.base_triangles)
    offsets = cap - head.centre
    reach = np.linalg.norm(offsets, axis=1)
    margin = reach - head.radius(offsets / reach[:, None])
    assert margin.min() > 0.004
