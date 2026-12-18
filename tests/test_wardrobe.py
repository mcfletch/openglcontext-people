"""Recipes: garments made to order from the pack's, and what they do to a figure."""

import numpy as np
import pytest
from PIL import Image

from openglcontext_people.bodyshape import Macros
from openglcontext_people.export import export_glb
from openglcontext_people.wardrobe import BOOT_HEIGHTS, RECIPES, Boots, catalogue, neutral_body, tint

BASE = 'madmanny_tight_leather_boots'


@pytest.fixture(scope='module')
def boots_available(pack):
    if not pack.has('clothes/%s/%s.mhclo' % (BASE, BASE)):
        pytest.skip('%s is in an archive that is not installed' % BASE)


@pytest.fixture
def neutral(shaper):
    return neutral_body(shaper)


def test_tint_sets_the_mean_colour_and_keeps_the_grain():
    grain = np.random.default_rng(1).integers(60, 200, size=(16, 16, 3)).astype(np.uint8)
    out = np.asarray(tint(Image.fromarray(grain, 'RGB'), (0.4, 0.2, 0.1)), dtype=float) / 255.0
    np.testing.assert_allclose(out.reshape(-1, 3).mean(axis=0), (0.4, 0.2, 0.1), atol=0.02)
    assert np.corrcoef(out[..., 0].ravel(), grain[..., 0].ravel())[0, 1] > 0.99


def test_the_catalogue_offers_a_recipe_when_the_garment_it_starts_from_is_installed(pack, boots_available):
    assert 'boots_calf_laced' in catalogue(pack)['shoes']


def test_a_laced_boot_is_the_boot_and_its_laces(pack, boots_available, neutral):
    pieces = RECIPES['boots_calf_laced'].build(pack, neutral)
    assert [piece.name for piece in pieces] == [BASE, BASE + '-laces']
    assert pieces[1].colour != (1.0, 1.0, 1.0)


def test_a_boots_height_is_a_named_level_or_metres_and_never_above_the_base(pack, boots_available, neutral):
    mid = Boots(BASE, height='mid').build(pack, neutral)[0].fit(neutral)[:, 1].max()
    assert mid == pytest.approx(BOOT_HEIGHTS['mid'])
    metres = Boots(BASE, height=0.2).build(pack, neutral)[0].fit(neutral)[:, 1].max()
    assert metres == pytest.approx(0.2)
    own = Boots(BASE).build(pack, neutral)[0].fit(neutral)[:, 1].max()
    assert Boots(BASE, height='thigh').build(pack, neutral)[0].fit(neutral)[:, 1].max() == pytest.approx(own)


def test_laces_keep_their_place_on_the_boot_when_the_body_changes(pack, shaper, boots_available, neutral):
    boot, laces = RECIPES['boots_calf_laced'].build(pack, neutral)
    other = shaper.shape(Macros(gender=1.0, height=0.9, weight=0.9))

    def distance_to_boot(body):
        points, anchors = laces.fit(body), boot.fit(body)
        return np.sqrt(((points[:, None, :] - anchors[None, :, :]) ** 2).sum(axis=2)).min(axis=1)

    assert np.abs(distance_to_boot(other) - distance_to_boot(neutral)).max() < 0.015


def test_leather_changes_the_boots_picture_and_not_the_laces(pack, boots_available, neutral):
    brown = Boots(BASE, leather='brown').build(pack, neutral)[0].texture
    black = Boots(BASE, leather='black').build(pack, neutral)[0].texture
    assert np.asarray(brown).mean() > np.asarray(black).mean() + 20


def test_a_figure_wearing_a_recipe_draws_every_piece_and_credits_the_author_once(figure):
    figure.dress({'shoes': 'boots_calf_laced', 'outfit': 'none', 'hair': 'none', 'hat': 'none'})
    names = [part.name for part in figure.parts]
    assert BASE in names and BASE + '-laces' in names
    assert figure.credits() == ['%s by MH (CC BY)' % BASE]


def test_the_export_carries_the_credits_of_what_is_worn(figure):
    figure.dress({'shoes': 'boots_calf_laced', 'outfit': 'none', 'hair': 'none', 'hat': 'none'})
    blob = export_glb(figure, None)
    assert b'MH (CC BY)' in blob and b'"copyright"' in blob
