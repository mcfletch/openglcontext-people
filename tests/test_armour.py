"""Plate armour: tubes round a limb, the kits made of them, and the metals they are in."""

import numpy as np
import pytest

from openglcontext_people.armour import KITS, joints, plate, sleeve
from openglcontext_people.materials import FABRICS, finish_of
from openglcontext_people.wardrobe import RECIPES, Armour, catalogue

DRESS = {'outfit': 'none', 'top': 'none', 'bottom': 'none', 'shoes': 'none', 'hat': 'none', 'hair': 'none'}


def cylinder(radius=0.05, height=1.0, rings=40, around=36):
    angles = np.linspace(0.0, 2.0 * np.pi, around, endpoint=False)
    return np.concatenate(
        [
            np.column_stack([radius * np.cos(angles), np.full(around, y), radius * np.sin(angles)])
            for y in np.linspace(0.0, height, rings)
        ]
    )


def tube(**options):
    settings = {'rings': 5, 'around': 12, 'thickness': 0.01, 'reach': 0.2, **options}
    return sleeve(cylinder(), np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), (0.2, 0.8), **settings)


def test_a_sleeve_stands_its_thickness_outside_the_surface_it_is_made_on():
    positions, _, _ = tube()
    radii = np.hypot(positions[:, 0], positions[:, 2])
    np.testing.assert_allclose(radii, 0.06, atol=0.002)
    assert positions[:, 1].min() == pytest.approx(0.2) and positions[:, 1].max() == pytest.approx(0.8)


def test_a_sleeve_faces_outwards():
    positions, triangles, _ = tube()
    corners = positions[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    outward = corners.mean(axis=1) * np.array([1.0, 0.0, 1.0])
    assert (np.einsum('ij,ij->i', normals, outward) > 0).all()


def test_a_sleeve_repeats_its_seam_so_its_picture_runs_once_round():
    positions, triangles, uv = tube(rings=4, around=10)
    assert len(positions) == 4 * 11 and len(triangles) == 3 * 10 * 2
    assert uv[:, 0].min() == 0.0 and uv[:, 0].max() == 1.0 and uv[:, 1].min() == 0.0 and uv[:, 1].max() == 1.0
    np.testing.assert_allclose(positions[0], positions[10], atol=1e-9)


def test_a_dome_draws_a_ring_in_and_a_flare_pushes_the_last_ring_out():
    plain = np.hypot(*tube()[0][:, [0, 2]].T).reshape(5, -1)[:, 0]
    domed = np.hypot(*tube(dome=[0.5, 1, 1, 1, 1])[0][:, [0, 2]].T).reshape(5, -1)[:, 0]
    flared = np.hypot(*tube(flare=0.02)[0][:, [0, 2]].T).reshape(5, -1)[:, 0]
    assert domed[0] == pytest.approx(0.5 * plain[0]) and domed[1] == pytest.approx(plain[1])
    assert flared[-1] == pytest.approx(plain[-1] + 0.02) and flared[0] == pytest.approx(plain[0])


def test_points_beyond_reach_do_not_widen_a_sleeve():
    cloud = np.concatenate([cylinder(), cylinder(radius=0.5)])
    positions, _, _ = sleeve(
        cloud,
        np.array([0.0, 0, 0]),
        np.array([0.0, 1.0, 0]),
        (0.2, 0.8),
        rings=3,
        around=8,
        thickness=0.01,
        reach=0.1,
    )
    assert np.hypot(positions[:, 0], positions[:, 2]).max() < 0.07


def test_the_joints_of_a_body_are_named_and_the_forearm_runs_from_the_elbow_to_the_hand(figure):
    joint = joints(figure.neutral())
    assert {'leftLowerArm', 'leftHand', 'neck', 'head', 'hips'} <= set(joint)
    assert joint['leftHand'][1] < joint['leftLowerArm'][1] < joint['leftUpperArm'][1]
    assert joint['head'][1] > joint['neck'][1] > joint['hips'][1]


@pytest.mark.parametrize('kit', sorted(KITS))
def test_every_kit_is_a_metal_garment_over_the_body_and_clear_of_it(figure, kit):
    neutral = figure.neutral()
    body = figure.skin_garment('body')
    armour = plate(kit, 'steel', body, neutral)
    assert armour.slot == 'over' and armour.fabric == 'steel' and not armour.skin
    assert finish_of(armour).metallic == 1.0
    assert 100 < len(armour.mesh.triangles) < 2500
    fitted = armour.fit(neutral)
    surface = body.fit(neutral)
    near = np.linalg.norm(fitted[:, None, :] - surface[None, ::3, :], axis=2).min(axis=1)
    assert near.min() > 0.001 and np.percentile(near, 5) > 0.008


def test_a_figure_wears_armour_at_both_levels_and_the_medium_kit_is_lighter(figure):
    counts = {}
    for level in ('high', 'medium'):
        figure.dress({**DRESS, 'over': 'armour_plate_steel'}, level=level)
        counts[level] = len(figure.pieces('over', 'armour_plate_steel')[0].mesh.triangles)
        assert len(figure.parts)
    assert counts['medium'] < 0.5 * counts['high']


def test_armour_is_made_from_the_body_so_it_needs_one():
    with pytest.raises(ValueError, match='body'):
        RECIPES['armour_plate_steel'].build(None, np.zeros((1, 3)))


def test_armour_follows_the_limbs_it_was_made_on(figure):
    neutral = figure.neutral()
    armour = plate('bracers', 'steel', figure.skin_garment('body'), neutral)
    hands = joints(neutral)['leftHand']
    low = neutral[armour.anchors][:, :, 1]
    assert low.min() > hands[1] - 0.25 and low.max() < joints(neutral)['leftUpperArm'][1] + 0.1


def test_the_kits_are_offered_in_three_metals():
    offered = catalogue()['over']
    assert all(
        'armour_%s_%s' % (kit, metal) in offered for kit in KITS for metal in ('steel', 'iron', 'bronze')
    )
    assert all(isinstance(recipe, Armour) for name, recipe in RECIPES.items() if name.startswith('armour_'))
    assert FABRICS['iron'].roughness > FABRICS['steel'].roughness
