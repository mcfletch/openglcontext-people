"""A figure at each level of detail stays inside the level's triangle budget."""

import numpy as np
import pytest

from opengl_people.bodyshape import Macros
from opengl_people.lod import LEVELS

LOOKS = {
    'a laced boot, a suit and short hair': {
        'hair': 'short04',
        'outfit': 'male_casualsuit03',
        'shoes': 'boots_calf_laced',
        'hat': 'none',
    },
    'long hair, a dress and a hat': {
        'hair': 'long01',
        'outfit': 'female_elegantsuit01',
        'shoes': 'shoes02',
        'hat': 'fedora01',
    },
    'nothing worn': {'hair': 'none', 'outfit': 'none', 'shoes': 'none', 'hat': 'none'},
}


def triangles(figure):
    return sum(len(part.triangles) for part in figure.parts)


@pytest.mark.parametrize('look', LOOKS.values(), ids=LOOKS.keys())
@pytest.mark.parametrize('level', ['high', 'medium'])
def test_a_figure_at_a_level_is_inside_its_budget(figure, look, level):
    figure.dress(look, level)
    assert triangles(figure) <= LEVELS[level]


def test_a_level_keeps_every_kind_of_part_and_the_body_gets_the_largest_share_of_a_bare_figure(figure):
    figure.dress(LOOKS['nothing worn'], 'high')
    sizes = {part.name: len(part.triangles) for part in figure.parts}
    assert sizes['body'] > 5000
    assert sizes['helper-l-eye'] == 140 and sizes['helper-r-eye'] == 140


def test_the_eyes_are_reduced_at_medium(figure):
    figure.dress(LOOKS['nothing worn'], 'medium')
    assert {part.name: len(part.triangles) for part in figure.parts}['helper-l-eye'] < 40


def test_a_lower_level_has_fewer_triangles_and_fewer_vertices(figure):
    counts = []
    for level in ('high', 'medium'):
        figure.dress(LOOKS['a laced boot, a suit and short hair'], level)
        counts.append((triangles(figure), sum(len(part.mesh.source) for part in figure.parts)))
    assert counts[0][0] > counts[1][0]
    assert counts[0][1] > counts[1][1]


def test_laces_are_drawn_at_high_and_not_below(figure):
    for level, expected in (('high', True), ('medium', False), (None, True)):
        figure.dress(LOOKS['a laced boot, a suit and short hair'], level)
        assert any(part.name.endswith('-laces') for part in figure.parts) is expected


def test_the_laces_of_a_figure_at_high_are_kept_whole_and_not_decimated(figure):
    figure.dress(LOOKS['a laced boot, a suit and short hair'], None)
    full = {part.name: len(part.triangles) for part in figure.parts}
    figure.dress(LOOKS['a laced boot, a suit and short hair'], 'high')
    assert {part.name: len(part.triangles) for part in figure.parts}[
        'madmanny_tight_leather_boots-laces'
    ] == full['madmanny_tight_leather_boots-laces']


def test_a_reduced_figure_stays_on_the_body_it_is_fitted_to(figure, shaper):
    look = LOOKS['a laced boot, a suit and short hair']
    figure.dress(look, None)
    figure.reshape(Macros(gender=1.0, height=0.9, weight=0.8), {})
    full = np.concatenate([part.rest_positions for part in figure.parts])
    figure.dress(look, 'high')
    reduced = np.concatenate([part.rest_positions for part in figure.parts])
    assert reduced[:, 1].max() == pytest.approx(full[:, 1].max(), abs=0.02)
    assert reduced[:, 1].min() == pytest.approx(full[:, 1].min(), abs=0.02)
    assert np.abs(reduced.min(axis=0) - full.min(axis=0)).max() < 0.03
    assert np.abs(reduced.max(axis=0) - full.max(axis=0)).max() < 0.03


def test_a_level_that_is_not_one_of_the_levels_is_an_error(figure):
    with pytest.raises(ValueError, match='level'):
        figure.dress(LOOKS['nothing worn'], 'ultra')


def test_the_level_is_remembered_and_dressing_again_at_it_changes_nothing(figure):
    figure.dress(LOOKS['nothing worn'], 'medium')
    assert figure.level == 'medium'
    assert figure.dress(LOOKS['nothing worn'], 'medium') is False
    assert figure.dress(LOOKS['nothing worn'], 'high') is True
