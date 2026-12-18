"""Skin pictures and the underwear painted into them."""

import numpy as np
import pytest

from openglcontext_people.skins import SkinLibrary, swimwear_mask
from openglcontext_people.wardrobe import RECIPES

DARK = (30, 30, 36)


def painted(picture) -> int:
    return int((np.asarray(picture.convert('RGB')) == DARK).all(axis=2).sum())


def library(shaper, pack):
    if not pack.available:
        pytest.skip('the system assets are not installed')
    return SkinLibrary(pack.path, swimwear_mask(shaper, 'top'), swimwear_mask(shaper, 'shorts'))


def mean_colour(picture):
    return np.asarray(picture.convert('RGB'), dtype=float).reshape(-1, 3).mean(axis=0)


def test_the_top_and_the_shorts_are_masks_of_different_parts_of_the_body(shaper):
    top, shorts = (
        np.asarray(swimwear_mask(shaper, 'top')) > 0,
        np.asarray(swimwear_mask(shaper, 'shorts')) > 0,
    )
    assert top.sum() > 0 and shorts.sum() > 0
    assert (top & shorts).sum() == 0


def test_a_skin_without_underwear_has_no_paint_on_it(shaper, pack):
    skins = library(shaper, pack)
    assert painted(skins.image('skins/young_caucasian_female', ())) == 0
    assert painted(skins.image('skins/young_caucasian_male', ())) == 0
    assert painted(skins.image('skins/young_caucasian_female')) > 0


def test_a_male_skin_gets_no_top_whatever_is_asked(shaper, pack):
    skins = library(shaper, pack)
    assert painted(skins.image('skins/young_caucasian_male', ('top',))) == 0
    assert painted(skins.image('skins/young_caucasian_female', ('top',))) > 0


def test_the_shorts_and_the_top_are_painted_apart(shaper, pack):
    skins = library(shaper, pack)
    both = painted(skins.image('skins/young_caucasian_female', ('top', 'shorts')))
    top = painted(skins.image('skins/young_caucasian_female', ('top',)))
    shorts = painted(skins.image('skins/young_caucasian_female', ('shorts',)))
    assert both == top + shorts and top > 0 and shorts > 0


def test_a_blend_without_underwear_has_no_paint_either(shaper, pack):
    from openglcontext_people.bodyshape import Macros

    skins = library(shaper, pack)
    key = skins.choose(Macros(gender=0.0, african=0.5, asian=0.0, caucasian=0.5))
    assert painted(skins.image(key, ())) == 0
    assert painted(skins.image(key)) > 0


def test_a_body_of_one_ancestry_wears_that_ancestrys_skin(shaper, pack):
    from openglcontext_people.bodyshape import Macros

    skins = library(shaper, pack)
    assert (
        skins.choose(Macros(gender=1.0, african=1.0, asian=0.0, caucasian=0.0)) == 'skins/young_african_male'
    )
    assert (
        skins.choose(Macros(gender=0.0, african=0.0, asian=0.0, caucasian=1.0))
        == 'skins/young_caucasian_female'
    )


def test_a_mixed_ancestry_wears_a_blend_of_the_skins(shaper, pack):
    from openglcontext_people.bodyshape import Macros

    skins = library(shaper, pack)
    key = skins.choose(Macros(gender=1.0, african=0.5, asian=0.0, caucasian=0.5))
    assert key.startswith('blend:')
    pure = [mean_colour(skins.image('skins/young_%s_male' % race)) for race in ('african', 'caucasian')]
    mixed = mean_colour(skins.image(key))
    low, high = np.minimum(*pure) - 1.0, np.maximum(*pure) + 1.0
    assert ((mixed >= low) & (mixed <= high)).all()


def test_the_skin_changes_gradually_as_one_ancestry_is_raised_and_does_not_toggle(shaper, pack):
    from openglcontext_people.bodyshape import Macros, rebalance_ancestry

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
    from openglcontext_people.bodyshape import Macros

    skins = library(shaper, pack)
    first = skins.choose(Macros(gender=1.0, african=0.500, asian=0.0, caucasian=0.500))
    second = skins.choose(Macros(gender=1.0, african=0.502, asian=0.0, caucasian=0.498))
    assert first == second


UNDER = {'hair': 'none', 'shoes': 'none', 'hat': 'none'}


@pytest.mark.parametrize(
    'worn,exposed',
    [
        ({}, ('top', 'shorts')),
        ({'outfit': 'male_casualsuit03'}, ()),
        ({'top': 'tunic_wool_walnut'}, ('shorts',)),
        ({'bottom': 'skirt_wool_woad'}, ('top',)),
        ({'top': 'tunic_wool_walnut', 'bottom': 'skirt_wool_woad'}, ()),
        ({'over': 'pinafore_wool_walnut'}, ()),
    ],
)
def test_underwear_is_painted_only_where_nothing_covers_it(figure, worn, exposed):
    for name in worn.values():
        recipe = RECIPES.get(name)
        if recipe is not None and not figure.pack.has('clothes/%s/%s.mhclo' % (recipe.base, recipe.base)):
            pytest.skip('%s is not installed' % name)
    figure.dress({'top': 'none', 'bottom': 'none', 'outfit': 'none', 'over': 'none', **UNDER, **worn})
    assert figure.exposed() == exposed


def test_a_clothed_figure_has_a_skin_with_no_paint_and_a_bare_one_has_it(figure):
    from openglcontext_people.skins import skin_for

    figure.dress({'outfit': 'male_casualsuit03', **UNDER})
    assert painted(skin_for(figure, {'gender': 1.0})) == 0
    figure.dress({'outfit': 'none', **UNDER})
    assert painted(skin_for(figure, {'gender': 1.0})) > 0
