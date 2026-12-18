"""A garment worn over another hides the parts of it that lie under or against its surface."""

from dataclasses import replace

import numpy as np
import pytest

from openglcontext_people.bodyshape import METRES_PER_UNIT, BaseMesh, Macros
from openglcontext_people.clothing import Garment
from openglcontext_people.layering import covered_skin, covered_triangles, trimmed_under
from openglcontext_people.tailoring import closest_triangles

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


def test_what_stands_well_clear_outside_the_upper_surface_is_not_covered():
    assert not covered_triangles(sleeve(0.32), sleeve(0.2, slot='shoes'), BASE).any()


def test_a_flared_leg_a_few_centimetres_off_the_boot_is_tucked_in_under_it():
    assert covered_triangles(sleeve(0.24), sleeve(0.2, slot='shoes'), BASE).all()


def test_what_is_above_the_upper_garments_rim_is_not_covered():
    upper = replace(sleeve(0.2, slot='shoes', top=0.5), ceiling=0.5)
    lower = sleeve(0.19)
    covered = covered_triangles(lower, upper, BASE)
    heights = lower.fit(BASE)[lower.mesh.base_triangles][:, :, 1].mean(axis=1)
    assert covered[heights < 0.35].all()
    assert not covered[heights > 0.6].any()
    # A triangle that reaches above the rim stays, so no gap is left over it.
    assert not covered[(heights > 0.45) & (heights < 0.55)].any()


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
    from openglcontext_people.wardrobe import neutral_body

    if not pack.has('clothes/%s/%s.mhclo' % (boots, boots)):
        pytest.skip('%s is in an archive that is not installed' % boots)
    neutral = neutral_body(shaper)
    jeans = Garment.load(pack, 'outfit', 'male_casualsuit03', texture_size=8)
    boot = Garment.load(pack, 'shoes', boots, texture_size=8)
    trimmed = trimmed_under(jeans, [boot], neutral)
    assert len(trimmed.mesh.triangles) < len(jeans.mesh.triangles)

    from openglcontext_people.tailoring import rim_height

    surface, triangles = boot.fit(neutral), boot.mesh.base_triangles
    fitted = trimmed.fit(neutral)
    corners = fitted[trimmed.mesh.base_triangles]
    # A triangle that reaches above the boot's rim stays, poking into the boot; the rest must not remain.
    below_rim = corners.mean(axis=1)[corners[:, :, 1].max(axis=1) <= rim_height(boot, neutral)]
    chosen, weights = closest_triangles(below_rim, surface, triangles)
    nearest = (surface[triangles[chosen]] * weights[:, :, None]).sum(axis=1)
    # No visible jeans triangle is left within a millimetre or two of the boot's surface.
    assert (np.linalg.norm(below_rim - nearest, axis=1) > 0.002).all()


def test_a_figure_hides_the_trousers_under_its_boots(figure):
    from openglcontext_people.clothing import Garment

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


def test_a_closed_upper_garment_covers_nothing_above_its_highest_point(pack, shaper):
    from openglcontext_people.tailoring import rim_height
    from openglcontext_people.wardrobe import neutral_body

    if not pack.has('clothes/culturalibre_hero_boots_3/culturalibre_hero_boots_3.mhclo'):
        pytest.skip('the boots are in an archive that is not installed')
    neutral = neutral_body(shaper)
    boot = Garment.load(pack, 'shoes', 'culturalibre_hero_boots_3', texture_size=8)
    jeans = Garment.load(pack, 'outfit', 'male_casualsuit03', texture_size=8)
    top = boot.fit(neutral)[:, 1].max()
    assert rim_height(boot, neutral) <= top
    kept = trimmed_under(jeans, [boot], neutral).fit(neutral)
    assert kept[:, 1].min() < top + 0.002


# -- bridging ------------------------------------------------------------------
def tucked(figure, boots='culturalibre_hero_boots_3'):
    """The jeans trimmed under boots, with and without the bridge to the skin."""
    if not figure.pack.has('clothes/%s/%s.mhclo' % (boots, boots)):
        pytest.skip('%s is in an archive that is not installed' % boots)
    neutral = figure.neutral()
    jeans = figure.pieces('outfit', 'male_casualsuit03')[0]
    boot = figure.pieces('shoes', boots)[0]
    plain = trimmed_under(jeans, [boot], neutral)
    bridged = trimmed_under(jeans, [boot], neutral, body=figure.skin_garment('body'))
    return jeans, boot, plain, bridged, neutral


def test_trousers_trimmed_under_boots_are_stitched_so_there_is_no_gap(figure):
    jeans, boot, plain, bridged, neutral = tucked(figure)
    assert len(bridged.mesh.triangles) > len(plain.mesh.triangles)
    assert len(bridged.mesh.source) > len(plain.mesh.source)
    assert bridged.mesh.triangles.max() < len(bridged.mesh.source)
    assert bridged.mesh.base_triangles.max() < len(bridged.anchors)


def test_a_trimmed_edge_is_stitched_to_the_open_edge_of_the_garment_over_it():
    from openglcontext_people.layering import _nearest_on_segments, _open_edges

    lower = sleeve(0.19, rings=11)
    upper = replace(sleeve(0.2, slot='shoes', top=0.5, rings=6), ceiling=0.5)
    stitched = trimmed_under(lower, [upper], BASE, body=sleeve(0.1, slot='body'))
    plain = trimmed_under(lower, [upper], BASE)
    new = stitched.fit(BASE)[len(plain.anchors) :]
    starts, ends = _open_edges(upper, BASE)
    on_rim, _ = _nearest_on_segments(new, starts, ends)
    assert len(new) and (on_rim < 1e-6).all()


def test_a_stitch_to_the_skin_ends_on_the_surface_of_the_body_on_every_shape(figure):
    jeans, boot, plain, bridged, neutral = tucked(figure)
    first_new = len(plain.anchors)
    body = figure.skin_garment('body')
    for macros in (
        Macros(gender=1.0),
        Macros(gender=1.0, height=0.9, weight=0.9),
        Macros(gender=0.0, height=0.1),
    ):
        positions = figure.shaper.shape(macros)
        new = bridged.fit(positions)[first_new:]
        surface = body.fit(positions)
        chosen, weights = closest_triangles(new, surface, body.mesh.base_triangles)
        touch = (surface[body.mesh.base_triangles[chosen]] * weights[:, :, None]).sum(axis=1)
        assert np.linalg.norm(new - touch, axis=1).max() < 0.002


def test_the_stitch_stays_near_the_edge_it_closes_on_every_shape(figure):
    jeans, boot, plain, bridged, neutral = tucked(figure)
    first_new = len(plain.anchors)
    # The strip runs from the edge the trimming left to what it was stitched to, a few centimetres at most.
    edge = bridged.mesh.source[bridged.mesh.triangles[len(plain.mesh.triangles) :]]
    for macros in (
        Macros(gender=1.0),
        Macros(gender=1.0, height=0.9, weight=0.9),
        Macros(gender=0.0, height=0.1),
    ):
        positions = bridged.fit(figure.shaper.shape(macros))
        spans = np.linalg.norm(positions[edge[:, 0]] - positions[edge[:, 1]], axis=1)
        assert np.isfinite(positions[first_new:]).all()
        assert spans.max() < 0.25


def test_a_garment_trimmed_with_no_body_to_bridge_to_is_not_bridged(figure):
    jeans, boot, plain, bridged, neutral = tucked(figure)
    assert len(plain.anchors) < len(bridged.anchors)


def test_the_figure_bridges_trousers_under_boots_and_not_hair_under_a_hat(figure):
    from openglcontext_people.layering import trimmed_under as trim

    figure.dress(
        {'outfit': 'male_casualsuit03', 'shoes': 'culturalibre_hero_boots_3', 'hair': 'none', 'hat': 'none'}
    )
    part = next(p for p in figure.parts if p.name == 'male_casualsuit03')
    jeans = figure.pieces('outfit', 'male_casualsuit03')[0]
    boot = figure.pieces('shoes', 'culturalibre_hero_boots_3')[0]
    unbridged = trim(jeans, [boot], figure.neutral())
    assert len(part.mesh.triangles) > len(unbridged.mesh.triangles)
    figure.dress({'outfit': 'none', 'shoes': 'none', 'hair': 'short04', 'hat': 'fedora01'})
    hair = next(p for p in figure.parts if p.name == 'short04')
    assert len(hair.garment.anchors) <= len(figure.pieces('hair', 'short04')[0].anchors)


def test_trousers_just_below_the_hem_of_a_coat_are_not_covered_by_it(figure):
    """A coat's hem is an edge: the trousers go on past it, and hiding them there leaves a band through to the body."""
    from openglcontext_people.wardrobe import RECIPES

    for name in ('coat_wool_walnut', 'trousers_wool_grey'):
        recipe = RECIPES[name]
        if not figure.pack.has('clothes/%s/%s.mhclo' % (recipe.base, recipe.base)):
            pytest.skip('%s is not installed' % name)
    neutral = figure.neutral()
    coat = RECIPES['coat_wool_walnut'].build(figure.pack, neutral)[0]
    trousers = RECIPES['trousers_wool_grey'].build(figure.pack, neutral)[0]
    covered = covered_triangles(trousers, coat, neutral)
    corners = trousers.fit(neutral)[trousers.mesh.base_triangles]
    hem_height = coat.fit(neutral)[:, 1].min()
    # Trousers wholly below the lowest point of the coat's hem have the coat nowhere over them.
    below = corners[:, :, 1].max(axis=1) < hem_height - 0.005
    under = corners[:, :, 1].min(axis=1) > hem_height + 0.1
    assert below.sum() > 100
    assert (covered & below).sum() < 0.05 * below.sum()
    assert (covered & under).sum() > 0.5 * under.sum()


def _heights(garment):
    return garment.fit(BASE)[garment.mesh.base_triangles][:, :, 1].mean(axis=1)


def test_skin_against_tight_cloth_is_hidden_and_skin_a_loose_garment_stands_off_is_not():
    body = sleeve(0.1, slot='body')
    inside = (_heights(body) > 0.15) & (_heights(body) < 0.85)
    assert covered_skin(body, [sleeve(0.105, slot='over')], BASE)[inside].all()
    assert covered_skin(body, [sleeve(0.098, slot='over')], BASE)[inside].all()
    assert not covered_skin(body, [sleeve(0.2, slot='over')], BASE).any()


def test_a_ring_of_skin_stays_at_the_edge_of_the_cloth_and_none_is_hidden_beyond_it():
    body = sleeve(0.1, slot='body')
    hidden = covered_skin(body, [sleeve(0.105, slot='over', top=0.5)], BASE)
    heights = _heights(body)
    assert hidden[(heights > 0.15) & (heights < 0.3)].all()
    assert not hidden[heights > 0.4].any()
    assert not hidden[heights < 0.1].any()


def test_skin_a_garment_lists_is_hidden_where_cloth_is_in_front_of_it_and_drawn_where_none_is():
    body = sleeve(0.1, slot='body')
    listed = np.ones(len(body.mesh.triangles), dtype=bool)
    loose = sleeve(0.2, slot='over', top=0.5)
    hidden = covered_skin(body, [loose], BASE, listed)
    heights = _heights(body)
    assert hidden[(heights > 0.15) & (heights < 0.3)].all()
    assert not hidden[heights > 0.6].any()
    assert not covered_skin(body, [loose], BASE).any()


def test_a_figure_shows_the_skin_of_the_neck_that_a_trimmed_robe_listed_as_hidden(figure):
    outfit = {'outfit': 'donitz_monk_robe', 'hat': 'donitz_monk_robe_hood', 'shoes': 'none', 'hair': 'none'}
    if not figure.pack.has('clothes/donitz_monk_robe/donitz_monk_robe.mhclo'):
        pytest.skip('the monk robe is not installed')
    figure.dress(outfit)
    body = next(part for part in figure.parts if part.garment.skin)
    neutral = figure.neutral()
    corners = neutral[body.mesh.base_triangles]
    centres = corners.mean(axis=1)
    head_height = neutral[:, 1].max()
    neck = (centres[:, 1] < head_height - 0.17) & (centres[:, 1] > head_height - 0.25)
    # The robe lists the neck skin as hidden and the hood trims the robe off it: the skin is drawn.
    assert neck.sum() > 20


def test_a_top_is_worn_over_the_bottom_and_trims_it(figure):
    outfit = {'outfit': 'none', 'shoes': 'none', 'hair': 'none', 'hat': 'none', 'over': 'none'}
    from openglcontext_people.wardrobe import RECIPES

    for name in ('tunic_wool_walnut', 'workpants_wool_walnut'):
        if not figure.pack.has('clothes/%s/%s.mhclo' % (RECIPES[name].base, RECIPES[name].base)):
            pytest.skip('%s is not installed' % name)
    figure.dress({**outfit, 'top': 'none', 'bottom': 'workpants_wool_walnut'})
    bare = next(part for part in figure.parts if part.name != 'body' and not part.name.startswith('eye'))
    count = len(bare.triangles)
    figure.dress({**outfit, 'top': 'tunic_wool_walnut', 'bottom': 'workpants_wool_walnut'})
    trousers = next(part for part in figure.parts if part.name == bare.name)
    assert len(trousers.triangles) < count


def test_the_skin_of_a_foot_inside_a_boot_is_not_drawn(figure):
    outfit = {
        'outfit': 'none',
        'top': 'none',
        'bottom': 'none',
        'hair': 'none',
        'hat': 'none',
        'over': 'none',
    }
    figure.dress({**outfit, 'shoes': 'none'})
    neutral = figure.neutral()

    def feet():
        body = next(part for part in figure.parts if part.garment.skin)
        centres = neutral[body.mesh.base_triangles].mean(axis=1)
        return int((centres[:, 1] < 0.08).sum())

    bare = feet()
    figure.dress({**outfit, 'shoes': 'rehmanpolanski_viking_boots'})
    assert bare > 100 and feet() < 0.25 * bare
