"""Skin pictures and the swimwear painted into them."""

import numpy as np
import pytest

from opengl_people.skins import SkinLibrary, swimwear_mask

DARK = (30, 30, 36)


def painted(picture) -> int:
    return int((np.asarray(picture.convert('RGB')) == DARK).all(axis=2).sum())


def test_trunks_cover_less_than_trunks_and_a_top(shaper):
    top, trunks = swimwear_mask(shaper, top=True), swimwear_mask(shaper, top=False)
    assert np.asarray(trunks).sum() > 0
    assert np.asarray(top).sum() > np.asarray(trunks).sum()


def test_the_trunks_are_the_shorts_of_the_swimwear(shaper):
    top, trunks = swimwear_mask(shaper, top=True), swimwear_mask(shaper, top=False)
    shorts = np.asarray(trunks) > 0
    assert (np.asarray(top)[shorts] > 0).all()


def test_a_male_skin_gets_the_trunks_and_a_female_skin_the_top_as_well(shaper, pack):
    if not pack.available:
        pytest.skip('the system assets are not installed')
    library = SkinLibrary(pack.path, swimwear_mask(shaper, top=True), swimwear_mask(shaper, top=False))
    male = library.image('skins/young_caucasian_male')
    female = library.image('skins/young_caucasian_female')
    assert painted(female) > painted(male) > 0


def test_a_library_given_no_trunks_paints_the_one_mask_on_every_skin(shaper, pack):
    if not pack.available:
        pytest.skip('the system assets are not installed')
    library = SkinLibrary(pack.path, swimwear_mask(shaper, top=True))
    assert painted(library.image('skins/young_caucasian_male')) == painted(
        library.image('skins/young_caucasian_female')
    )


def library(shaper, pack):
    if not pack.available:
        pytest.skip('the system assets are not installed')
    return SkinLibrary(pack.path, swimwear_mask(shaper, top=True), swimwear_mask(shaper, top=False))


def mean_colour(picture):
    return np.asarray(picture.convert('RGB'), dtype=float).reshape(-1, 3).mean(axis=0)


def test_a_body_of_one_ancestry_wears_that_ancestrys_skin(shaper, pack):
    from opengl_people.bodyshape import Macros

    skins = library(shaper, pack)
    assert (
        skins.choose(Macros(gender=1.0, african=1.0, asian=0.0, caucasian=0.0)) == 'skins/young_african_male'
    )
    assert (
        skins.choose(Macros(gender=0.0, african=0.0, asian=0.0, caucasian=1.0))
        == 'skins/young_caucasian_female'
    )


def test_a_mixed_ancestry_wears_a_blend_of_the_skins(shaper, pack):
    from opengl_people.bodyshape import Macros

    skins = library(shaper, pack)
    key = skins.choose(Macros(gender=1.0, african=0.5, asian=0.0, caucasian=0.5))
    assert key.startswith('blend:')
    pure = [mean_colour(skins.image('skins/young_%s_male' % race)) for race in ('african', 'caucasian')]
    mixed = mean_colour(skins.image(key))
    low, high = np.minimum(*pure) - 1.0, np.maximum(*pure) + 1.0
    assert ((mixed >= low) & (mixed <= high)).all()


def test_the_skin_changes_gradually_as_one_ancestry_is_raised_and_does_not_toggle(shaper, pack):
    from opengl_people.bodyshape import Macros, rebalance_ancestry

    skins = library(shaper, pack)
    previous = {'african': 0.0, 'asian': 0.0, 'caucasian': 1.0}
    brightness = []
    for value in np.linspace(0.0, 1.0, 21):
        shares = rebalance_ancestry(previous, {**previous, 'african': float(value)})
        picture = skins.image(skins.choose(Macros(gender=1.0, **shares)))
        brightness.append(mean_colour(picture).mean())
    steps = np.abs(np.diff(brightness))
    assert steps.max() < 0.4 * abs(brightness[-1] - brightness[0])


def test_blending_quantises_so_a_slider_does_not_make_a_picture_per_step(shaper, pack):
    from opengl_people.bodyshape import Macros

    skins = library(shaper, pack)
    first = skins.choose(Macros(gender=1.0, african=0.500, asian=0.0, caucasian=0.500))
    second = skins.choose(Macros(gender=1.0, african=0.502, asian=0.0, caucasian=0.498))
    assert first == second


def test_a_skin_without_swimwear_has_no_paint_on_it(shaper, pack):
    skins = library(shaper, pack)
    assert painted(skins.image('skins/young_caucasian_female', swimwear=False)) == 0
    assert painted(skins.image('skins/young_caucasian_male', swimwear=False)) == 0
    assert painted(skins.image('skins/young_caucasian_female')) > 0


def test_a_blend_without_swimwear_has_no_paint_either(shaper, pack):
    from opengl_people.bodyshape import Macros

    skins = library(shaper, pack)
    key = skins.choose(Macros(gender=0.0, african=0.5, asian=0.0, caucasian=0.5))
    assert painted(skins.image(key, swimwear=False)) == 0
    assert painted(skins.image(key)) > 0


def test_a_clothed_figure_has_a_skin_with_no_swimwear_and_a_bare_one_has_it(figure, shaper, pack):
    from opengl_people.skins import skin_for

    figure.dress({'outfit': 'male_casualsuit03', 'shoes': 'none', 'hair': 'none', 'hat': 'none'})
    assert painted(skin_for(figure, {'gender': 1.0})) == 0
    figure.dress({'outfit': 'none', 'shoes': 'none', 'hair': 'none', 'hat': 'none'})
    assert painted(skin_for(figure, {'gender': 1.0})) > 0
