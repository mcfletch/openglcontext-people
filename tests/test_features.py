"""Secondary sexual features, the muscle range and ancestry."""

import numpy as np
import pytest

from openglcontext_people.bodyshape import (
    DETAILS,
    MUSCLE_REACH,
    Macros,
    muscle_from_slider,
    rebalance_ancestry,
)
from openglcontext_people.editor.controls import PAGES


def body(shaper, details=None, **macros):
    return shaper.shape(Macros(**macros), details)[shaper.base.groups['body'].source]


def chest_front(points):
    """The most forward point of the chest, as a fraction of height 0.70 to 0.78."""
    height = points[:, 1].max()
    band = points[
        (points[:, 1] > 0.70 * height) & (points[:, 1] < 0.78 * height) & (np.abs(points[:, 0]) < 0.2)
    ]
    return band[:, 2].max()


# -- breasts ----------------------------------------------------------------
def test_breast_size_grows_a_female_chest(shaper):
    small = chest_front(body(shaper, gender=0.0, cupsize=0.0))
    average = chest_front(body(shaper, gender=0.0, cupsize=0.5))
    large = chest_front(body(shaper, gender=0.0, cupsize=1.0))
    assert small < average - 0.005 and large > average + 0.005


def test_breast_firmness_changes_the_shape_of_a_female_chest(shaper):
    soft = body(shaper, gender=0.0, cupsize=1.0, firmness=0.0)
    firm = body(shaper, gender=0.0, cupsize=1.0, firmness=1.0)
    assert np.abs(soft - firm).max() > 0.005


def test_the_breast_macros_do_nothing_to_a_male_body(shaper):
    plain = body(shaper, gender=1.0)
    assert np.abs(body(shaper, gender=1.0, cupsize=1.0, firmness=0.0) - plain).max() < 1e-9


def test_the_default_breast_macros_add_no_target(shaper):
    weights = shaper.macro_weights(Macros(gender=0.0))
    assert not [name for name in weights if name.startswith('breast/')]


def test_a_chest_between_genders_has_a_share_of_the_breast_targets(shaper):
    weights = shaper.macro_weights(Macros(gender=0.25, cupsize=1.0))
    shares = [amount for name, amount in weights.items() if name.startswith('breast/')]
    assert shares and max(shares) == pytest.approx(0.75, abs=0.01)


def breast_detail_changes(shaper, category, sign=1.0):
    plain = body(shaper, gender=0.0)
    moved = body(shaper, {category: sign}, gender=0.0)
    return np.abs(moved - plain).max()


@pytest.mark.parametrize(
    'category',
    [
        'breast-dist-decr-incr',
        'breast-point-decr-incr',
        'breast-volume-vert-down-up',
        'breast-trans-down-up',
        'nipple-size-decr-incr',
        'buttocks-volume-decr-incr',
        'hip-scale-depth-decr-incr',
        'hip-trans-backward-forward',
    ],
)
def test_each_secondary_feature_slider_moves_the_body(shaper, category):
    assert category in {detail.category for page in DETAILS.values() for detail in page}
    assert breast_detail_changes(shaper, category) > 0.003
    assert breast_detail_changes(shaper, category, -1.0) > 0.003


def test_the_editor_offers_the_features_on_pages_of_their_own():
    assert PAGES['Chest'][:2] == ['cupsize', 'firmness']
    assert 'breast_point_decr_incr' in PAGES['Chest']
    assert 'buttocks_volume_decr_incr' in PAGES['Hips']
    assert max(len(page) for page in PAGES.values()) <= 12


# -- muscle -------------------------------------------------------------------
def test_the_muscle_slider_keeps_its_middle_and_ends_and_reaches_further_at_the_top():
    assert muscle_from_slider(0.0) == 0.0
    assert muscle_from_slider(0.5) == 0.5
    assert muscle_from_slider(1.0) == MUSCLE_REACH
    assert 0.5 < muscle_from_slider(0.75) < MUSCLE_REACH
    assert muscle_from_slider(0.25) == 0.25


def test_from_sliders_applies_the_muscle_range():
    assert Macros.from_sliders({'muscle': 1.0, 'gender': 1.0}).muscle == MUSCLE_REACH
    assert Macros.from_sliders({'gender': 0.2}).muscle == 0.5


def test_muscle_past_maxmuscle_continues_the_targets(shaper):
    plain = body(shaper, gender=1.0)
    top = np.linalg.norm(body(shaper, gender=1.0, muscle=1.0) - plain, axis=1).mean()
    reach = np.linalg.norm(body(shaper, gender=1.0, muscle=MUSCLE_REACH) - plain, axis=1).mean()
    assert reach > 1.8 * top


# -- ancestry -------------------------------------------------------------------
def test_raising_one_ancestry_lowers_the_others_in_proportion():
    before = {'african': 0.2, 'asian': 0.3, 'caucasian': 0.5}
    after = rebalance_ancestry(before, {'african': 0.6, 'asian': 0.3, 'caucasian': 0.5})
    assert sum(after.values()) == pytest.approx(1.0)
    assert after['african'] == pytest.approx(0.6)
    assert after['asian'] / after['caucasian'] == pytest.approx(0.3 / 0.5)


def test_an_ancestry_taken_to_one_leaves_nothing_for_the_others():
    after = rebalance_ancestry(
        {'african': 0.2, 'asian': 0.3, 'caucasian': 0.5}, {'african': 1.0, 'asian': 0.3, 'caucasian': 0.5}
    )
    assert after == {'african': 1.0, 'asian': 0.0, 'caucasian': 0.0}


def test_when_the_others_are_nothing_the_remainder_is_shared_equally():
    after = rebalance_ancestry(
        {'african': 1.0, 'asian': 0.0, 'caucasian': 0.0}, {'african': 0.4, 'asian': 0.0, 'caucasian': 0.0}
    )
    assert after == {'african': 0.4, 'asian': pytest.approx(0.3), 'caucasian': pytest.approx(0.3)}


def test_ancestry_that_has_not_changed_is_left_alone():
    same = {'african': 0.2, 'asian': 0.3, 'caucasian': 0.5}
    assert rebalance_ancestry(same, dict(same)) == same


def test_the_ancestry_sliders_of_the_controls_stay_adding_up_to_one():
    from openglcontext_people.editor.controls import PersonControls

    controls = PersonControls()
    controls.settle_ancestry()
    controls.african = 0.8
    controls.settle_ancestry()
    total = controls.african + controls.asian + controls.caucasian
    assert total == pytest.approx(1.0)
    assert controls.african == pytest.approx(0.8)
    assert controls.asian == pytest.approx(0.1) and controls.caucasian == pytest.approx(0.1)
    controls.caucasian = 0.5
    controls.settle_ancestry()
    assert controls.african + controls.asian + controls.caucasian == pytest.approx(1.0)
    assert controls.caucasian == pytest.approx(0.5)


def test_resetting_the_controls_does_not_read_as_a_move_of_one_ancestry():
    from openglcontext_people.editor.controls import PersonControls

    controls = PersonControls()
    controls.african = 0.9
    controls.settle_ancestry()
    controls.reset()
    controls.settle_ancestry()
    assert (controls.african, controls.asian, controls.caucasian) == pytest.approx((1 / 3, 1 / 3, 1 / 3))
