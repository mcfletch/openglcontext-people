"""Trimming a garment at a height, binding new geometry to a body, tubes and laces."""

from dataclasses import replace

import numpy as np
import pytest

from openglcontext_people.bodyshape import METRES_PER_UNIT, BaseMesh
from openglcontext_people.clothing import Garment
from openglcontext_people.tailoring import (
    attachment,
    bind_points,
    closest_triangles,
    cut_at,
    cut_below,
    lace_up,
    surface_z,
    tube,
)

#: Eight base-mesh vertices in a rough box, 1 m tall, centred on the origin.
BASE = np.array(
    [
        [-0.5, 0.0, -0.5], [0.5, 0.0, -0.5], [-0.5, 1.0, -0.5], [0.5, 1.0, -0.5],
        [-0.5, 0.0, 0.5], [0.5, 0.0, 0.5], [-0.5, 1.0, 0.5], [0.5, 1.0, 0.5],
    ]
)  # fmt: skip


def sleeve(rings: int = 5) -> Garment:
    """A square tube standing on y = 0, ``rings`` rings tall, bound to the box's corner vertices."""
    corners = [(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)]
    anchors, weights, offsets, uvs = [], [], [], []
    for ring in range(rings):
        height = ring / (rings - 1)
        for x, z in corners:
            # Bound to the bottom-left-back corner with an offset in decimetres that puts it in place.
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
            polygons.append([(a, a), (b, b), (b + 4, b + 4), (a + 4, a + 4)])
    mesh = BaseMesh._group('sleeve', polygons, np.asarray(uvs, dtype=np.float32))
    scales = [(0, 1, 1.0 / METRES_PER_UNIT), (0, 2, 1.0 / METRES_PER_UNIT), (0, 4, 1.0 / METRES_PER_UNIT)]
    return Garment(
        'sleeve', 'shoes', np.asarray(anchors), np.asarray(weights), np.asarray(offsets), scales,
        np.arange(0, 8), mesh, licence='cc-by', author='tester',
    )  # fmt: skip


def test_cut_at_flattens_the_top_onto_a_plane_and_drops_what_is_above_it():
    garment = sleeve()
    cut = cut_at(garment, BASE, 0.6)
    fitted = cut.fit(BASE)
    assert fitted[:, 1].max() == pytest.approx(0.6)
    assert fitted[:, 1].min() == pytest.approx(0.0)
    assert len(cut.mesh.source) < len(garment.mesh.source)
    assert cut.mesh.triangles.max() < len(cut.mesh.source)


def test_cut_below_flattens_the_bottom_onto_a_plane_and_drops_what_is_under_it():
    garment = sleeve()
    cut = cut_below(garment, BASE, 0.4)
    fitted = cut.fit(BASE)
    assert fitted[:, 1].min() == pytest.approx(0.4)
    assert fitted[:, 1].max() == pytest.approx(garment.fit(BASE)[:, 1].max())
    assert len(cut.mesh.source) < len(garment.mesh.source)
    assert cut.mesh.triangles.max() < len(cut.mesh.source)


def test_cut_below_leaves_a_garment_above_the_plane_as_it_was():
    garment = sleeve()
    cut = cut_below(garment, BASE, -5.0)
    np.testing.assert_allclose(cut.fit(BASE), garment.fit(BASE))
    assert len(cut.mesh.triangles) == len(garment.mesh.triangles)


def test_cut_at_leaves_a_garment_below_the_plane_as_it_was():
    garment = sleeve()
    cut = cut_at(garment, BASE, 5.0)
    np.testing.assert_allclose(cut.fit(BASE), garment.fit(BASE))
    assert len(cut.mesh.triangles) == len(garment.mesh.triangles)


def test_a_cut_garment_follows_the_body_it_is_fitted_to():
    cut = cut_at(sleeve(), BASE, 0.6)
    taller = BASE * np.array([1.0, 2.0, 1.0])
    assert cut.fit(taller)[:, 1].max() == pytest.approx(1.2)


def test_bind_points_reproduces_the_points_on_the_body_they_were_made_on():
    garment = sleeve()
    points = np.array([[0.1, 0.3, 0.1], [-0.15, 0.8, 0.0]])
    anchors, weights, offsets = bind_points(garment, BASE, points)
    held = attachment(garment, BASE, 'bead', points, np.array([[0, 1, 0]]))
    np.testing.assert_allclose(held.fit(BASE)[: len(points)], points, atol=1e-9)
    assert anchors.shape == (2, 9) and weights.shape == (2, 9) and offsets.shape == (2, 3)


def test_bound_points_move_with_the_body():
    garment = sleeve()
    points = np.array([[0.1, 0.5, 0.1]])
    held = attachment(garment, BASE, 'bead', points, np.array([[0, 0, 0]]))
    wide = BASE * np.array([2.0, 1.0, 1.0])
    # The bound corner is at x = -0.5, which becomes -1.0; the point's 0.6 m from it becomes 1.2 m.
    assert held.fit(wide)[0, 0] == pytest.approx(-1.0 + 1.2)


def test_an_attachment_copies_the_licence_and_credit_of_what_it_is_bound_to():
    held = attachment(sleeve(), BASE, 'laces', np.array([[0.0, 0.5, 0.0]]), np.array([[0, 0, 0]]))
    assert (held.licence, held.author, held.name) == ('cc-by', 'tester', 'laces')
    assert held.deleted.size == 0


def test_a_tube_has_a_ring_of_vertices_per_path_point_and_a_quad_pair_between_rings():
    path = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.5]])
    positions, triangles = tube(path, 0.1, sides=4)
    assert positions.shape == (12, 3)
    assert len(triangles) == 2 * 4 * 2
    ring = positions[:4] - path[0]
    np.testing.assert_allclose(np.linalg.norm(ring, axis=1), 0.1)
    assert abs(ring @ np.array([0.0, 1.0, 0.0])).max() < 1e-9


def test_a_tube_along_any_direction_keeps_its_radius_and_stays_finite():
    for direction in (
        np.array([1.0, 0, 0]),
        np.array([0, 1.0, 0]),
        np.array([0, 0, 1.0]),
        np.array([1.0, 1, 1]),
    ):
        path = np.array([np.zeros(3), direction, direction * 2])
        positions, _ = tube(path, 0.05)
        assert np.isfinite(positions).all()
        np.testing.assert_allclose(np.linalg.norm(positions[:4] - path[0], axis=1), 0.05)


def test_surface_z_finds_the_front_of_the_triangles_above_a_point():
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=float)
    triangles = np.array([[0, 1, 2], [3, 4, 5]])
    z = surface_z(positions, triangles, np.array([[0.2, 0.2], [5.0, 5.0]]))
    assert z[0] == pytest.approx(1.0)
    assert np.isnan(z[1])


def test_a_tubes_triangles_face_away_from_its_axis():
    path = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0]])
    positions, triangles = tube(path, 0.1, sides=6)
    corners = positions[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    outward = corners.mean(axis=1) * np.array([1.0, 0.0, 1.0])
    assert (np.einsum('ij,ij->i', normals, outward) > 0).all()


def boot_pair(top: float = 0.4):
    """Two open cylinders of radius 0.05 either side of x = 0, facing +z, as triangles over vertices."""
    positions, triangles = [], []
    for centre in (-0.1, 0.1):
        base = len(positions)
        for y in np.linspace(0.0, top, 9):
            for angle in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                positions.append([centre + 0.05 * np.cos(angle), y, 0.05 * np.sin(angle)])
        for ring in range(8):
            for s in range(12):
                a, b = base + ring * 12 + s, base + ring * 12 + (s + 1) % 12
                triangles += [[a, b, b + 12], [a, b + 12, a + 12]]
    return np.asarray(positions), np.asarray(triangles)


def test_lace_up_puts_laces_on_the_front_of_each_boot_of_a_pair():
    positions, triangles = boot_pair()
    laces, strands = lace_up(positions, triangles, top=0.4, start=0.1)
    assert len(laces) and strands.max() < len(laces)
    for side in (-1.0, 1.0):
        mine = laces[laces[:, 0] * side > 0]
        assert len(mine)
        # In front of the boot's axis, and not buried in it: no cord is more than a lace's width inside.
        assert mine[:, 2].max() > 0.05
        radial = np.hypot(mine[:, 0] - side * 0.1, mine[:, 2])
        assert radial.min() > 0.05 - 0.005


def test_lace_up_stays_between_the_start_and_the_top():
    positions, triangles = boot_pair()
    laces, _ = lace_up(positions, triangles, top=0.4, start=0.1)
    assert laces[:, 1].min() >= 0.1 - 0.01
    assert laces[:, 1].max() <= 0.4


def test_lace_up_makes_nothing_for_a_boot_that_does_not_reach_the_start_height():
    positions, triangles = boot_pair(top=0.05)
    laces, strands = lace_up(positions, triangles, top=0.05, start=0.1)
    assert len(laces) == 0 and len(strands) == 0


def test_a_cut_garment_has_a_ceiling_at_the_lowest_point_of_its_rim():
    assert cut_at(sleeve(), BASE, 0.6).ceiling == pytest.approx(0.6)
    assert cut_at(sleeve(), BASE, 5.0).ceiling == pytest.approx(1.0)


def test_a_body_triangle_reaching_above_the_ceiling_is_not_hidden():
    from openglcontext_people.bodyshape import GroupMesh

    body = GroupMesh(
        'body',
        np.arange(8),
        np.zeros((8, 2), np.float32),
        np.array([[0, 1, 4], [2, 3, 6]], dtype=np.uint32),
        np.array([[0, 1, 4], [2, 3, 6]]),
    )
    garment = cut_at(sleeve(), BASE, 0.6)
    garment = replace(garment, deleted=np.array([0, 2]))
    both = garment.hidden_body_triangles(body)
    assert both.tolist() == [True, True]  # no ceiling is given: any deleted corner hides the triangle
    low = garment.hidden_body_triangles(body, BASE)
    assert low.tolist() == [True, False]  # the second reaches y = 1.0, above the ceiling of 0.6


def test_a_point_on_a_garments_surface_stays_on_it_on_every_body():
    garment = sleeve()
    fitted = garment.fit(BASE)
    corners = garment.mesh.base_triangles[3]
    on_surface = fitted[corners].mean(axis=0)
    held = attachment(garment, BASE, 'bead', on_surface[None, :], np.array([[0, 0, 0]]))
    for body in (BASE * np.array([2.0, 1.0, 1.0]), BASE * np.array([1.0, 3.0, 0.5])):
        expected = garment.fit(body)[corners].mean(axis=0)
        np.testing.assert_allclose(held.fit(body)[0], expected, atol=1e-9)


def test_closest_triangles_picks_the_nearest_triangle_and_its_weights():
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 5], [1, 0, 5], [0, 1, 5]], dtype=float)
    triangles = np.array([[0, 1, 2], [3, 4, 5]])
    chosen, weights = closest_triangles(
        np.array([[0.25, 0.25, 1.0], [0.25, 0.25, 4.0]]), positions, triangles
    )
    assert chosen.tolist() == [0, 1]
    np.testing.assert_allclose(weights[0], [0.5, 0.25, 0.25])


def test_the_shortlist_finds_the_same_surface_as_looking_at_every_triangle(pack, shaper):
    from openglcontext_people.clothing import Garment
    from openglcontext_people.wardrobe import neutral_body

    if not pack.has('clothes/male_casualsuit03/male_casualsuit03.mhclo'):
        pytest.skip('the system assets are not installed')
    garment = Garment.load(pack, 'outfit', 'male_casualsuit03', texture_size=8)
    fitted = garment.fit(neutral_body(shaper))
    rng = np.random.default_rng(3)
    points = fitted[rng.integers(0, len(fitted), 200)] + rng.normal(0, 0.01, (200, 3))
    triangles = garment.mesh.base_triangles
    exact = closest_triangles(points, fitted, triangles, near=0)
    quick = closest_triangles(points, fitted, triangles)

    def at(found):
        return (fitted[triangles[found[0]]] * found[1][:, :, None]).sum(axis=1)

    gap = np.linalg.norm(points - at(quick), axis=1) - np.linalg.norm(points - at(exact), axis=1)
    assert gap.max() < 0.003


def test_a_point_held_at_two_places_is_reproduced_and_takes_the_shares_of_their_bindings():
    from openglcontext_people.tailoring import bind_blended

    garment = sleeve()
    points = np.array([[0.1, 0.3, 0.1], [-0.15, 0.8, 0.0]])
    shares = np.array([0.25, 0.75])
    holds = [(shares, points + [0.0, -0.1, 0.0]), (1.0 - shares, points + [0.0, 0.1, 0.0])]
    anchors, weights, offsets = bind_blended(garment, BASE, points, holds)
    assert anchors.shape == (2, 18) and weights.shape == (2, 18)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    held = attachment(garment, BASE, 'bead', points, np.array([[0, 1, 0]]), holds=holds)
    np.testing.assert_allclose(held.fit(BASE)[: len(points)], points, atol=1e-9)
    assert np.allclose(weights[0, :9].sum(), 0.25) and np.allclose(weights[0, 9:].sum(), 0.75)
