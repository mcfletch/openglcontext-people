"""Hair: kept off the scalp, shaded matte, reduced only as far as it holds together, painted at a distance."""

import numpy as np
import pytest
from PIL import Image

from openglcontext_people.bodyshape import Macros
from openglcontext_people.clothing import Garment
from openglcontext_people.lod import LEVELS, SLACK, reduce_garment, scalp_under
from openglcontext_people.materials import finish_of, mean_colour
from openglcontext_people.skins import paint_scalp
from openglcontext_people.tailoring import closest_triangles
from openglcontext_people.wardrobe import neutral_body

BARE = {'outfit': 'none', 'shoes': 'none', 'hat': 'none'}


def available(pack, name):
    if not pack.has('hair/%s/%s.mhclo' % (name, name)):
        pytest.skip('%s is not installed' % name)


def test_hair_is_lifted_off_the_scalp_and_clothes_are_not(pack):
    available(pack, 'short04')
    assert Garment.load(pack, 'hair', 'short04', texture_size=8).lift == 0.003
    assert Garment.load(pack, 'outfit', 'male_casualsuit03', texture_size=8).lift == 0.0


def test_a_figures_hair_is_drawn_its_lift_further_out_than_the_garment_is_fitted(figure):
    figure.dress({**BARE, 'hair': 'short04'})
    figure.reshape(Macros(gender=1.0), {})
    hair = next(part for part in figure.parts if part.name == 'short04')
    fitted = hair.garment.fit(figure.positions)[hair.mesh.source]
    moved = np.linalg.norm(hair.rest_positions - fitted, axis=1)
    figure.dress({**BARE, 'hair': 'none'})
    assert moved.mean() == pytest.approx(0.003, rel=0.01)
    assert moved.max() < 0.0031


def test_the_hair_is_lifted_out_from_the_head_and_not_into_it(figure):
    figure.dress({**BARE, 'hair': 'short04'})
    figure.reshape(Macros(gender=1.0), {})
    hair = next(part for part in figure.parts if part.name == 'short04')
    fitted = hair.garment.fit(figure.positions)[hair.mesh.source]
    centre = figure.positions[figure.shaper.base.groups['body'].source][:, :].mean(axis=0)
    head = np.array([centre[0], figure.height - 0.11, centre[2] + 0.0])
    outwards = np.einsum('ij,ij->i', hair.rest_positions - fitted, fitted - head)
    figure.dress({**BARE, 'hair': 'none'})
    assert (outwards > 0).mean() > 0.9


def test_hair_is_matte_with_a_soft_sheen_and_cloth_takes_the_files_shininess(pack):
    available(pack, 'short04')
    hair = finish_of(Garment.load(pack, 'hair', 'short04', texture_size=8))
    assert hair.roughness >= 0.6 and hair.specular < 0.5 and hair.sheen is not None
    cloth = Garment.load(pack, 'outfit', 'male_casualsuit03', texture_size=8)
    assert finish_of(cloth).sheen is None
    assert finish_of(cloth).roughness == pytest.approx(max(0.35, 1.0 - cloth.shininess))


def test_the_sheen_of_dark_hair_is_dark(pack):
    available(pack, 'short04')
    hair = Garment.load(pack, 'hair', 'short04', texture_size=8)
    assert max(finish_of(hair).sheen) < 0.5 + max(mean_colour(hair))


def test_the_mean_colour_counts_only_opaque_pixels():
    picture = Image.new('RGBA', (4, 4), (200, 100, 50, 255))
    picture.paste((0, 0, 0, 0), (0, 0, 4, 2))
    garment = Garment.__new__(Garment)
    garment.texture, garment.colour = picture, (1.0, 1.0, 1.0)
    assert mean_colour(garment) == pytest.approx((200 / 255, 100 / 255, 50 / 255))


@pytest.mark.parametrize('name', ['bob01', 'braid01'])
def test_hair_reduced_with_an_error_limit_keeps_to_the_limit(pack, shaper, name):
    available(pack, name)
    neutral = neutral_body(shaper)
    hair = Garment.load(pack, 'hair', name, texture_size=8)
    small = reduce_garment(hair, neutral, 100, max_error=0.004)
    assert 100 < len(small.mesh.triangles) < len(hair.mesh.triangles)
    chosen, weights = closest_triangles(small.fit(neutral), hair.fit(neutral), hair.mesh.base_triangles)
    nearest = (hair.fit(neutral)[hair.mesh.base_triangles[chosen]] * weights[:, :, None]).sum(axis=1)
    assert np.percentile(np.linalg.norm(small.fit(neutral) - nearest, axis=1), 95) < 0.012


@pytest.mark.parametrize('name', ['bob01', 'braid01', 'ponytail01', 'short04'])
def test_a_figure_at_high_keeps_its_hair_and_stays_in_its_budget(figure, name):
    available(figure.pack, name)
    figure.dress({**BARE, 'hair': name}, 'high')
    assert any(part.name == name for part in figure.parts)
    assert sum(len(part.triangles) for part in figure.parts) <= LEVELS['high'] * SLACK


@pytest.mark.parametrize('name', ['bob01', 'braid01', 'long01', 'short04'])
def test_a_figure_at_medium_has_no_hair_mesh_and_stays_in_its_budget(figure, name):
    available(figure.pack, name)
    figure.dress({**BARE, 'hair': name}, 'medium')
    assert not any(part.name == name for part in figure.parts)
    assert sum(len(part.triangles) for part in figure.parts) <= LEVELS['medium'] * SLACK
    assert len(figure.scalp_paint) == 1


def test_a_figure_at_high_paints_nothing(figure):
    figure.dress({**BARE, 'hair': 'short04'}, 'high')
    assert figure.scalp_paint == []


def test_the_scalp_under_short_hair_is_a_patch_of_the_head(figure):
    available(figure.pack, 'short04')
    hair = figure.pieces('hair', 'short04')[0]
    body = figure.skin_garment('body')
    mask = scalp_under(hair, body, figure.neutral())
    fitted = body.fit(figure.neutral())
    heights = fitted[body.mesh.base_triangles[mask]][:, :, 1]
    assert 20 < mask.sum() < len(mask) // 3
    assert heights.min() > 0.8 * figure.neutral()[:, 1].max()


def test_paint_scalp_fills_the_masked_triangles_with_the_colour():
    picture = Image.new('RGB', (16, 16), (10, 10, 10))
    texcoords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    triangles = np.array([[0, 1, 2], [1, 3, 2]])
    painted = paint_scalp(picture, texcoords, triangles, [(np.array([True, False]), (1.0, 0.0, 0.5))])
    pixels = np.asarray(painted)
    assert (pixels == (255, 0, 128)).all(axis=2).sum() > 40
    assert (np.asarray(picture) == 10).all()


def test_paint_scalp_with_no_paint_is_the_same_picture():
    picture = Image.new('RGB', (4, 4))
    assert paint_scalp(picture, np.zeros((3, 2), np.float32), np.zeros((0, 3), int), []) is picture


@pytest.mark.parametrize('level', [None, 'high', 'medium'])
def test_hair_wholly_under_a_hood_does_not_stop_a_figure_being_dressed(figure, level):
    available(figure.pack, 'short04')
    if not figure.pack.has('clothes/donitz_monk_robe_hood/donitz_monk_robe_hood.mhclo'):
        pytest.skip('the hood is not installed')
    figure.dress({**BARE, 'hair': 'short04', 'hat': 'donitz_monk_robe_hood'}, level)
    assert figure.parts
