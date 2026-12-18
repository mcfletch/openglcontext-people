"""Eyes: the pack's eyeballs with an iris, in a colour of the user's choosing."""

import numpy as np
import pytest

from openglcontext_people.bodyshape import Macros
from openglcontext_people.clothing import EYE_COLOURS, Garment
from openglcontext_people.editor.controls import PAGES, PersonControls
from openglcontext_people.export import export_glb
from openglcontext_people.lod import LEVELS, SLACK
from openglcontext_people.materials import finish_of

BARE = {'outfit': 'none', 'shoes': 'none', 'hair': 'none', 'hat': 'none'}


def eyes_of(figure):
    return next(part for part in figure.parts if part.garment.slot == 'eyes')


def test_a_figure_has_eyeballs_with_an_iris_picture_and_no_helper_mesh(figure):
    figure.dress(BARE)
    assert eyes_of(figure).garment.texture is not None
    assert not [part for part in figure.parts if part.name.startswith('helper')]
    assert len(eyes_of(figure).triangles) == 172


def test_the_eyes_sit_in_the_sockets_of_the_head(figure):
    figure.dress(BARE)
    figure.reshape(Macros(gender=1.0), {})
    eyes = eyes_of(figure).rest_positions
    assert abs(eyes[:, 0].min() + eyes[:, 0].max()) < 0.005
    assert figure.height - 0.2 < eyes[:, 1].mean() < figure.height - 0.05
    assert 0.1 < eyes[:, 2].mean() < 0.16


def iris_colour(figure, name):
    """The mean colour of the most saturated tenth of the eye picture: the iris, not the white of the eye."""
    figure.dress({**BARE, 'eyes': name})
    pixels = np.asarray(eyes_of(figure).garment.texture.convert('RGB'), dtype=float).reshape(-1, 3)
    saturation = pixels.max(axis=1) - pixels.min(axis=1)
    return pixels[saturation >= np.quantile(saturation, 0.9)].mean(axis=0)


def test_the_iris_colour_changes_the_picture(figure):
    brown, blue, green = (iris_colour(figure, name) for name in ('brown', 'blue', 'green'))
    assert brown[0] > brown[2] + 20
    assert blue[2] > blue[0] + 20
    assert green[1] > green[2] + 10 and green[1] > blue[0]
    assert np.abs(brown - blue).max() > 40


def test_every_iris_colour_the_pack_offers_loads(pack):
    for name in EYE_COLOURS:
        eyes = Garment.load(
            pack, 'eyes', 'low-poly', texture_size=16, material_file='eyes/materials/%s.mhmat' % name
        )
        assert eyes.texture is not None and eyes.licence == 'cc0'


def test_eyes_default_to_brown_and_a_new_figure_has_them(figure):
    figure.dress(BARE)
    assert figure.outfit['eyes'] == 'brown'


def test_a_hat_does_not_hide_the_eyes_under_its_brim(figure):
    figure.dress({**BARE, 'hat': 'fedora01'})
    assert len(eyes_of(figure).triangles) == 172


def test_a_shape_slider_moves_the_eyes_with_the_head(figure):
    figure.dress(BARE)
    figure.reshape(Macros(gender=1.0, height=0.0), {})
    low = eyes_of(figure).rest_positions[:, 1].mean()
    figure.reshape(Macros(gender=1.0, height=1.0), {})
    assert eyes_of(figure).rest_positions[:, 1].mean() > low + 0.4


def test_the_eyes_are_glossy(figure):
    figure.dress(BARE)
    assert finish_of(eyes_of(figure).garment).roughness < 0.2


def test_the_export_carries_the_eyes_with_their_iris_picture(figure):
    figure.dress(BARE)
    blob = export_glb(figure, None)
    assert b'low-poly' in blob and b'image/png' in blob


def test_the_editor_offers_the_iris_colours_and_reads_the_choice_back():
    assert 'eyes' in PAGES['Outfit']
    controls = PersonControls()
    assert controls.looks()['eyes'] == 'brown'
    controls.eyes = 'ice'
    assert controls.looks()['eyes'] == 'ice'


@pytest.mark.parametrize('level', ['high', 'medium'])
def test_the_eyes_stay_in_the_budget_at_every_level(figure, level):
    figure.dress(BARE, level)
    assert sum(len(part.triangles) for part in figure.parts) <= LEVELS[level] * SLACK
    assert eyes_of(figure).garment.slot == 'eyes'
