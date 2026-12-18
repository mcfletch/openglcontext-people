"""Plain cloth: woven textures in dye colours, and garments dressed in them."""

import numpy as np
import pytest

from openglcontext_people.clothing import Garment
from openglcontext_people.lod import LEVELS, SLACK
from openglcontext_people.materials import DYES, FABRICS, cloth_texture, finish_of
from openglcontext_people.wardrobe import RECIPES, Dyed, catalogue, neutral_body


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
        installed = not recipe.base or pack.has('clothes/%s/%s.mhclo' % (recipe.base, recipe.base))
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
from openglcontext_people.clothing import SLOTS  # noqa: E402 - the outfit tests follow the cloth tests
from openglcontext_people.wardrobe import OUTFITS  # noqa: E402


def available(pack, slot, name):
    recipe = RECIPES.get(name)
    base = recipe.base if recipe is not None else name
    return not base or pack.has('clothes/%s/%s.mhclo' % (base, base))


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
    from openglcontext_people.editor.controls import PAGES, PersonControls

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
    from openglcontext_people.editor.controls import PersonControls

    controls = PersonControls()
    controls.settle_preset()
    controls.preset = 'peasant_man'
    controls.settle_preset()
    controls.hat = 'none'
    controls.settle_preset()
    assert controls.looks()['hat'] == 'none'
    assert controls.looks()['top'] == OUTFITS['peasant_man']['top']


def test_the_none_preset_leaves_what_is_worn_alone():
    from openglcontext_people.editor.controls import PersonControls

    controls = PersonControls()
    controls.settle_preset()
    controls.hat = 'beanie_knit_grey'
    controls.settle_preset()
    assert controls.looks()['hat'] == 'beanie_knit_grey'


def test_the_generator_dresses_a_preset_and_explicit_slots_win(figure, pack):
    from openglcontext_people.generate import looks_for

    looks = looks_for({'preset': 'peasant_man', 'hat': 'none', 'eyes': 'blue'})
    assert looks['top'] == OUTFITS['peasant_man']['top']
    assert looks['hat'] == 'none' and looks['eyes'] == 'blue'
    assert looks['outfit'] == 'none'
    assert looks_for({})['eyes'] == 'brown'


# -- aprons -------------------------------------------------------------------


def neck_to_floor(figure):
    return figure.neutral()[figure.shaper.base.groups['body'].source][:, 1].max()


@pytest.mark.parametrize(
    'name', ['apron_bib_linen_bleached', 'apron_smith_leather_walnut', 'apron_waist_canvas_undyed']
)
def test_an_apron_is_a_panel_and_its_straps_made_for_the_body(figure, name):
    pieces = RECIPES[name].build(figure.pack, figure.neutral(), 'high', figure.skin_garment('body'))
    panel = pieces[0]
    assert panel.slot == 'over' and not panel.skin and panel.texture is not None
    assert 100 < len(panel.mesh.triangles) < 400
    assert panel.licence == 'cc0' and panel.credit == ''


def test_a_bib_and_a_smiths_apron_have_straps_and_a_waist_apron_has_a_tie_only(figure):
    body, neutral = figure.skin_garment('body'), figure.neutral()
    bib = RECIPES['apron_bib_linen_bleached'].build(figure.pack, neutral, 'high', body)
    smith = RECIPES['apron_smith_leather_walnut'].build(figure.pack, neutral, 'high', body)
    waist = RECIPES['apron_waist_canvas_undyed'].build(figure.pack, neutral, 'high', body)
    assert len(bib) == 2 and len(smith) == 2 and len(waist) == 2
    neck = lambda straps: straps.fit(neutral)[:, 1].max()  # noqa: E731 - a one-use measure
    assert neck(bib[1]) > neutral[:, 1].max() * 0.8 and neck(smith[1]) > neutral[:, 1].max() * 0.8
    assert neck(waist[1]) < neutral[:, 1].max() * 0.7


def test_an_apron_has_far_fewer_triangles_at_medium_and_no_straps(figure):
    body, neutral = figure.skin_garment('body'), figure.neutral()
    high = RECIPES['apron_bib_linen_bleached'].build(figure.pack, neutral, 'high', body)
    medium = RECIPES['apron_bib_linen_bleached'].build(figure.pack, neutral, 'medium', body)
    assert len(medium) == 1
    assert len(medium[0].mesh.triangles) < len(high[0].mesh.triangles) / 3
    assert len(medium[0].mesh.triangles) < 80


def test_the_smiths_apron_is_leather_and_the_bakers_is_cotton_or_linen():
    assert RECIPES['apron_smith_leather_walnut'].fabric == 'leather'
    assert RECIPES['apron_bib_linen_bleached'].fabric == 'linen'


def test_an_aprons_picture_is_the_cloth_it_is_made_of(figure):
    piece = RECIPES['apron_smith_leather_black'].build(
        figure.pack, figure.neutral(), 'high', figure.skin_garment('body')
    )[0]
    assert piece.fabric == 'leather'
    assert mean(piece.texture).mean() < 0.25


def test_the_apron_of_the_pack_is_not_offered_any_more():
    assert not any(
        isinstance(recipe, Dyed) and recipe.base == 'elvs_ladies_apron' for recipe in RECIPES.values()
    )
    assert 'elvs_ladies_apron' not in SLOTS['over'][1]


def test_an_apron_worn_over_a_skirt_and_blouse_dresses_the_figure_inside_the_budget(figure):
    figure.dress(
        {
            **dict.fromkeys(SLOTS, 'none'),
            'top': 'blouse_linen_bleached',
            'bottom': 'skirt_wool_woad',
            'over': 'apron_bib_linen_undyed',
        },
        'high',
    )
    assert any(part.name.startswith('apron') for part in figure.parts)
    assert sum(len(part.triangles) for part in figure.parts) <= 10_000 * 1.05


# -- vests --------------------------------------------------------------------
from openglcontext_people.wardrobe import Vest  # noqa: E402


@pytest.fixture
def vest(figure):
    recipe = RECIPES['vest_fleece_undyed']
    if not figure.pack.has('clothes/%s/%s.mhclo' % (recipe.base, recipe.base)):
        pytest.skip('the shirt it is cut from is not installed')
    return recipe.build(figure.pack, figure.neutral(), 'high', figure.skin_garment('body'))[0]


def test_a_vest_has_no_sleeves_and_stays_inside_the_width_of_the_torso(figure, vest):
    neutral = figure.neutral()
    height = neutral[:, 1].max()
    assert np.abs(vest.fit(neutral)[:, 0]).max() < 0.105 * height + 0.03


def test_a_vest_is_open_at_the_front_and_ends_at_the_hip(figure, vest):
    neutral = figure.neutral()
    height = neutral[:, 1].max()
    fitted = vest.fit(neutral)
    assert fitted[:, 1].min() == pytest.approx(RECIPES['vest_fleece_undyed'].hem * height, abs=0.02)
    centres = fitted[vest.mesh.base_triangles].mean(axis=1)
    front_middle = (
        (np.abs(centres[:, 0]) < 0.006) & (centres[:, 2] > 0.0) & (centres[:, 1] > fitted[:, 1].min() + 0.06)
    )
    assert not front_middle.any()


def test_a_vest_is_a_garment_over_the_others_in_fleece_standing_clear_of_them(vest):
    assert vest.slot == 'over' and vest.fabric == 'fleece' and vest.lift >= 0.015
    assert vest.texture is not None and finish_of(vest).roughness >= 0.9


def test_a_vest_is_lighter_than_the_shirt_it_is_cut_from(figure, vest, pack):
    base = Garment.load(pack, 'top', RECIPES['vest_fleece_undyed'].base)
    assert len(vest.mesh.triangles) < len(base.mesh.triangles) * 0.85


def test_the_vests_are_offered_in_fleece_leather_and_wool():
    kinds = {name.split('_')[1] for name in RECIPES if name.startswith('vest_')}
    assert {'fleece', 'leather', 'wool'} <= kinds
    assert all(isinstance(recipe, Vest) for name, recipe in RECIPES.items() if name.startswith('vest_'))


# -- metals -------------------------------------------------------------------
def test_metals_are_metallic_and_cloth_is_not():
    assert all(FABRICS[name].metallic == 1.0 for name in ('steel', 'iron', 'bronze'))
    assert all(
        spec.metallic == 0.0 for name, spec in FABRICS.items() if name not in ('steel', 'iron', 'bronze')
    )


def test_a_metal_garment_takes_its_finish_from_its_metal(figure):
    from dataclasses import replace

    body = figure.skin_garment('body')
    steel = replace(body, skin=False, fabric='steel')
    wool = replace(body, skin=False, fabric='wool')
    assert finish_of(steel).metallic == 1.0
    assert finish_of(steel).roughness == pytest.approx(FABRICS['steel'].roughness)
    assert finish_of(wool).metallic == 0.0


def test_a_brushed_metal_picture_is_streaked_along_one_axis():
    pixels = np.asarray(cloth_texture('steel', 'steel', size=256), dtype=float).mean(axis=2)
    along_rows = np.abs(np.diff(pixels, axis=1)).mean()
    along_columns = np.abs(np.diff(pixels, axis=0)).mean()
    assert along_rows < 0.6 * along_columns
