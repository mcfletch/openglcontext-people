"""A garment worn over another hides the parts of it that lie under or against its surface."""

from dataclasses import replace

import numpy as np
import pytest

from opengl_people.bodyshape import METRES_PER_UNIT, BaseMesh
from opengl_people.clothing import Garment
from opengl_people.layering import covered_triangles, trimmed_under
from opengl_people.tailoring import closest_triangles

#: Eight base-mesh vertices in a rough box, 1 m tall, centred on the origin.
BASE = np.array(
    [
        [-0.5, 0.0, -0.5], [0.5, 0.0, -0.5], [-0.5, 1.0, -0.5], [0.5, 1.0, -0.5],
        [-0.5, 0.0, 0.5], [0.5, 0.0, 0.5], [-0.5, 1.0, 0.5], [0.5, 1.0, 0.5],
    ]
)  # fmt: skip


def sleeve(radius: float, rings: int = 6, slot: str = 'outfit', top: float = 1.0) -> Garment:
    """A square tube of the given half-width standing on y = 0, ``rings`` rings up to ``top``."""
    corners = [(-radius, -radius), (radius, -radius), (radius, radius), (-radius, radius)]
    anchors, weights, offsets, uvs = [], [], [], []
    for ring in range(rings):
        height = top * ring / (rings - 1)
        for x, z in corners:
            anchors.append([0, 1, 2])
            weights.append([1.0, 0.0, 0.0])
            offsets.append(
                [(x + 0.5) / METRES_PER_UNIT, height / METRES_PER_UNIT, (z + 0.5) / METRES_PER_UNIT]
            )
            uvs.append([x, height])
    polygons = []
    for ring in range(rings - 1):
        for side in range(4):
            a, b = ring * 4 + side, ring * 4 + (side + 1) % 4
            # Wound so that the normals face outwards.
            polygons.append([(a, a), (a + 4, a + 4), (b + 4, b + 4), (b, b)])
    mesh = BaseMesh._group('sleeve', polygons, np.asarray(uvs, dtype=np.float32))
    scales = [(0, 1, 1.0 / METRES_PER_UNIT), (0, 2, 1.0 / METRES_PER_UNIT), (0, 4, 1.0 / METRES_PER_UNIT)]
    return Garment(
        'sleeve%.3f' % radius, slot, np.asarray(anchors), np.asarray(weights), np.asarray(offsets), scales,
        np.zeros(0, dtype=np.int64), mesh, licence='cc0',
    )  # fmt: skip


def test_the_tube_helper_faces_its_triangles_outwards():
    garment = sleeve(0.2)
    corners = garment.fit(BASE)[garment.mesh.base_triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    outward = corners.mean(axis=1) * np.array([1.0, 0.0, 1.0])
    assert (np.einsum('ij,ij->i', normals, outward) > 0).all()


def test_what_lies_inside_the_upper_surface_is_covered():
    covered = covered_triangles(sleeve(0.19), sleeve(0.2, slot='shoes'), BASE)
    assert covered.all()


def test_what_lies_against_the_upper_surface_is_covered_so_the_two_do_not_fight():
    assert covered_triangles(sleeve(0.2015), sleeve(0.2, slot='shoes'), BASE).all()


def test_what_stands_clear_outside_the_upper_surface_is_not_covered():
    assert not covered_triangles(sleeve(0.25), sleeve(0.2, slot='shoes'), BASE).any()


def test_what_is_above_the_upper_garments_rim_is_not_covered():
    upper = replace(sleeve(0.2, slot='shoes', top=0.5), ceiling=0.5)
    lower = sleeve(0.19)
    covered = covered_triangles(lower, upper, BASE)
    heights = lower.fit(BASE)[lower.mesh.base_triangles][:, :, 1].mean(axis=1)
    assert covered[heights < 0.35].all()
    assert not covered[heights > 0.6].any()


def test_a_garment_trimmed_under_another_loses_the_covered_triangles_and_keeps_the_rest():
    lower = sleeve(0.19)
    upper = replace(sleeve(0.2, slot='shoes', top=0.5), ceiling=0.5)
    trimmed = trimmed_under(lower, [upper], BASE)
    assert 0 < len(trimmed.mesh.triangles) < len(lower.mesh.triangles)
    assert len(trimmed.mesh.base_triangles) == len(trimmed.mesh.triangles)
    assert trimmed.mesh.triangles.max() < len(trimmed.mesh.source)


def test_a_garment_under_nothing_is_returned_as_it_is():
    lower = sleeve(0.19)
    assert trimmed_under(lower, [], BASE) is lower
    far = sleeve(0.19)
    assert (
        trimmed_under(lower, [sleeve(2.0, slot='shoes', top=0.1)], BASE).mesh.triangles.shape
        == far.mesh.triangles.shape
    )


@pytest.mark.parametrize(
    'boots', ['culturalibre_hero_boots_1', 'culturalibre_hero_boots_3', 'culturalibre_male_boots']
)
def test_jeans_do_not_fight_the_form_fitting_boots_worn_over_them(pack, shaper, boots):
    from opengl_people.wardrobe import neutral_body

    if not pack.has('clothes/%s/%s.mhclo' % (boots, boots)):
        pytest.skip('%s is in an archive that is not installed' % boots)
    neutral = neutral_body(shaper)
    jeans = Garment.load(pack, 'outfit', 'male_casualsuit03', texture_size=8)
    boot = Garment.load(pack, 'shoes', boots, texture_size=8)
    trimmed = trimmed_under(jeans, [boot], neutral)
    assert len(trimmed.mesh.triangles) < len(jeans.mesh.triangles)

    surface, triangles = boot.fit(neutral), boot.mesh.base_triangles
    fitted = trimmed.fit(neutral)
    centres = fitted[trimmed.mesh.base_triangles].mean(axis=1)
    below_rim = centres[
        centres[:, 1] < (boot.ceiling if boot.ceiling is not None else surface[:, 1].max()) - 0.01
    ]
    chosen, weights = closest_triangles(below_rim, surface, triangles)
    nearest = (surface[triangles[chosen]] * weights[:, :, None]).sum(axis=1)
    # No visible jeans triangle is left within a millimetre or two of the boot's surface.
    assert (np.linalg.norm(below_rim - nearest, axis=1) > 0.002).all()


def test_a_figure_hides_the_trousers_under_its_boots(figure):
    from opengl_people.clothing import Garment

    figure.dress({'outfit': 'male_casualsuit03', 'shoes': 'none', 'hair': 'none', 'hat': 'none'})
    bare = {part.name: len(part.triangles) for part in figure.parts}
    figure.dress(
        {'outfit': 'male_casualsuit03', 'shoes': 'culturalibre_hero_boots_1', 'hair': 'none', 'hat': 'none'}
    )
    worn = {part.name: len(part.triangles) for part in figure.parts}
    assert worn['male_casualsuit03'] < bare['male_casualsuit03']
    assert isinstance(figure.pieces('outfit', 'male_casualsuit03')[0], Garment)
    assert len(figure.pieces('outfit', 'male_casualsuit03')[0].mesh.triangles) == bare['male_casualsuit03']


def test_a_figure_hides_the_hair_under_its_hat(figure):
    figure.dress({'outfit': 'none', 'shoes': 'none', 'hair': 'short04', 'hat': 'none'})
    bare = {part.name: len(part.triangles) for part in figure.parts}['short04']
    figure.dress({'outfit': 'none', 'shoes': 'none', 'hair': 'short04', 'hat': 'fedora01'})
    assert {part.name: len(part.triangles) for part in figure.parts}['short04'] < bare


def test_a_garment_is_not_trimmed_by_one_worn_under_it(figure):
    figure.dress(
        {'outfit': 'male_casualsuit03', 'shoes': 'culturalibre_hero_boots_1', 'hair': 'none', 'hat': 'none'}
    )
    boots = [part for part in figure.parts if part.name == 'culturalibre_hero_boots_1'][0]
    assert len(boots.triangles) == len(figure.pieces('shoes', 'culturalibre_hero_boots_1')[0].mesh.triangles)
