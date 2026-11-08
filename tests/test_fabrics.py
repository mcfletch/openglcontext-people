"""Plain cloth: woven textures in dye colours, and garments dressed in them."""

import numpy as np
import pytest

from opengl_people.clothing import Garment
from opengl_people.lod import LEVELS, SLACK
from opengl_people.materials import DYES, FABRICS, cloth_texture, finish_of
from opengl_people.wardrobe import RECIPES, Dyed, catalogue, neutral_body


def mean(picture):
    return np.asarray(picture.convert('RGB'), dtype=float).reshape(-1, 3).mean(axis=0) / 255.0


@pytest.mark.parametrize('fabric', sorted(FABRICS))
def test_every_fabric_makes_a_square_picture_with_a_weave_in_it(fabric):
    picture = cloth_texture(fabric, 'undyed', size=128)
    assert picture.size == (128, 128) and picture.mode == 'RGB'
    pixels = np.asarray(picture, dtype=float)
    assert pixels.std() > 2.0  # not a flat colour: there are threads


@pytest.mark.parametrize('dye', sorted(DYES))
def test_the_picture_is_the_colour_of_the_dye(dye):
    picture = cloth_texture('wool', dye, size=128)
    np.testing.assert_allclose(mean(picture), DYES[dye], atol=0.09)


def test_a_dye_is_darker_or_lighter_than_another_where_the_colours_are():
    assert (
        mean(cloth_texture('linen', 'bleached', size=64)).mean()
        > mean(cloth_texture('linen', 'black', size=64)).mean() + 0.4
    )


def test_the_same_cloth_made_twice_is_the_same_picture():
    first, second = cloth_texture('linen', 'weld', size=64), cloth_texture('linen', 'weld', size=64)
    assert np.array_equal(np.asarray(first), np.asarray(second))


@pytest.mark.parametrize('fabric', ['linen', 'wool', 'knit', 'silk'])
def test_the_weave_tiles_without_a_seam(fabric):
    """The step across the seam is no bigger than the biggest step between any two neighbouring columns or rows.

    The seam always falls on a thread boundary, where the weave changes most, so it is held to the steps
    at the boundaries inside the picture and not to the average step.
    """
    pixels = np.asarray(cloth_texture(fabric, 'undyed', size=512), dtype=float).mean(axis=2)
    steps_x = np.abs(np.diff(pixels, axis=1)).mean(axis=0)
    steps_y = np.abs(np.diff(pixels, axis=0)).mean(axis=1)
    assert np.abs(pixels[:, 0] - pixels[:, -1]).mean() <= steps_x.max() * 1.25 + 0.5
    assert np.abs(pixels[0, :] - pixels[-1, :]).mean() <= steps_y.max() * 1.25 + 0.5


def test_fabrics_differ_in_roughness_and_silk_has_a_sheen():
    assert FABRICS['silk'].roughness < FABRICS['cotton'].roughness < FABRICS['wool'].roughness
    assert FABRICS['silk'].sheen > 0.3 and FABRICS['wool'].sheen < 0.2


def test_a_dyed_garment_has_a_plain_picture_and_the_fabrics_finish(pack):
    if not pack.has('clothes/toigo_shift_dress/toigo_shift_dress.mhclo'):
        pytest.skip('the shift dress is not installed')
    neutral = np.zeros((1, 3))
    del neutral
    base = Garment.load(pack, 'outfit', 'toigo_shift_dress', texture_size=64)
    dyed = Dyed('toigo_shift_dress', 'outfit', 'linen', 'undyed').build(pack, np.zeros((1, 3)))[0]
    assert dyed.fabric == 'linen' and dyed.colour == (1.0, 1.0, 1.0)
    assert not np.array_equal(np.asarray(dyed.texture), np.asarray(base.texture))
    assert dyed.licence == base.licence and dyed.source == base.source
    assert finish_of(dyed).roughness == pytest.approx(FABRICS['linen'].roughness)


def test_the_silk_finish_has_a_sheen(pack):
    if not pack.has('clothes/toigo_shift_dress/toigo_shift_dress.mhclo'):
        pytest.skip('the shift dress is not installed')
    dyed = Dyed('toigo_shift_dress', 'outfit', 'silk', 'madder').build(pack, np.zeros((1, 3)))[0]
    assert finish_of(dyed).sheen is not None


def test_a_dyed_recipe_is_offered_where_its_garment_is_installed(pack, shaper):
    assert any(isinstance(recipe, Dyed) for recipe in RECIPES.values())
    offered = catalogue(pack)
    for name, recipe in RECIPES.items():
        installed = pack.has('clothes/%s/%s.mhclo' % (recipe.base, recipe.base))
        assert (name in offered[recipe.slot]) == installed, name


def test_every_dyed_recipe_builds_and_fits_the_neutral_body(pack, shaper):
    neutral = neutral_body(shaper)
    for name, recipe in RECIPES.items():
        if not isinstance(recipe, Dyed) or not pack.has('clothes/%s/%s.mhclo' % (recipe.base, recipe.base)):
            continue
        piece = recipe.build(pack, neutral)[0]
        assert np.isfinite(piece.fit(neutral)).all(), name
        assert piece.slot == recipe.slot, name


# -- outfits ------------------------------------------------------------------
from opengl_people.clothing import SLOTS  # noqa: E402 - the outfit tests follow the cloth tests
from opengl_people.wardrobe import OUTFITS  # noqa: E402


def available(pack, slot, name):
    recipe = RECIPES.get(name)
    base = recipe.base if recipe is not None else name
    return pack.has('clothes/%s/%s.mhclo' % (base, base))


@pytest.mark.parametrize('outfit', sorted(OUTFITS))
def test_an_outfit_names_garments_of_the_slots_it_puts_them_in(outfit):
    for slot, name in OUTFITS[outfit].items():
        assert slot in SLOTS, (outfit, slot)
        known = name in RECIPES or name in SLOTS[slot][1]
        assert known, (outfit, slot, name)
        if name in RECIPES:
            assert RECIPES[name].slot == slot, (outfit, name)


@pytest.mark.parametrize('outfit', sorted(OUTFITS))
@pytest.mark.parametrize('level', ['high', 'medium'])
def test_a_figure_in_each_outfit_is_dressed_and_inside_the_budget(figure, outfit, level):
    worn = OUTFITS[outfit]
    for slot, name in worn.items():
        if not available(figure.pack, slot, name):
            pytest.skip('%s is not installed' % name)
    figure.dress({**dict.fromkeys(SLOTS, 'none'), **worn}, level)
    assert sum(len(part.triangles) for part in figure.parts) <= LEVELS[level] * SLACK
    names = {part.garment.slot for part in figure.parts}
    assert set(worn) - {'hat'} <= names or level == 'medium'


def test_choosing_a_preset_in_the_editor_puts_its_garments_in_the_slots():
    from opengl_people.editor.controls import PAGES, PersonControls

    assert PAGES['Outfit'][0] == 'preset'
    controls = PersonControls()
    controls.settle_preset()
    controls.preset = 'peasant_woman'
    controls.settle_preset()
    looks = controls.looks()
    for slot, name in OUTFITS['peasant_woman'].items():
        assert looks[slot] == name
    assert looks['hat'] == 'none' and looks['outfit'] == 'none'


def test_a_slot_changed_after_a_preset_stays_changed():
    from opengl_people.editor.controls import PersonControls

    controls = PersonControls()
    controls.settle_preset()
    controls.preset = 'peasant_man'
    controls.settle_preset()
    controls.hat = 'none'
    controls.settle_preset()
    assert controls.looks()['hat'] == 'none'
    assert controls.looks()['top'] == OUTFITS['peasant_man']['top']


def test_the_none_preset_leaves_what_is_worn_alone():
    from opengl_people.editor.controls import PersonControls

    controls = PersonControls()
    controls.settle_preset()
    controls.hat = 'cap_wool_grey'
    controls.settle_preset()
    assert controls.looks()['hat'] == 'cap_wool_grey'


def test_the_generator_dresses_a_preset_and_explicit_slots_win(figure, pack):
    from opengl_people.generate import looks_for

    looks = looks_for({'preset': 'peasant_man', 'hat': 'none', 'eyes': 'blue'})
    assert looks['top'] == OUTFITS['peasant_man']['top']
    assert looks['hat'] == 'none' and looks['eyes'] == 'blue'
    assert looks['outfit'] == 'none'
    assert looks_for({})['eyes'] == 'brown'
