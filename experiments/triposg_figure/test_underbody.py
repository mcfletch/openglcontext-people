"""The body under the clothes, fitted and hidden, on a tube with known answers."""

import numpy as np
import pytest
import trimesh
import underbody


def shell(radius, length=2.0, rings=9, sides=24, hole=False):
    """An open tube along y from 0 to ``length`` of the given radius, faces outward; with ``hole`` a gap cut in the +x side."""
    angles = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ys = np.linspace(0, length, rings)
    positions = np.array([[radius * np.cos(a), y, radius * np.sin(a)] for y in ys for a in angles])
    faces = []
    for r in range(rings - 1):
        for s in range(sides):
            a, b = r * sides + s, r * sides + (s + 1) % sides
            faces += [(a, b, a + sides), (b, b + sides, a + sides)]
    faces = np.array(faces)
    if hole:
        centre = positions[faces].mean(axis=1)
        faces = faces[~((centre[:, 0] > 0.8 * radius) & (np.abs(centre[:, 1] - length / 2) < 0.4))]
    return positions, faces


class TestShrinkInside:
    def axis(self, points):
        return np.column_stack([np.zeros(len(points)), points[:, 1], np.zeros(len(points))])

    def test_a_point_outside_the_surface_is_pulled_in_behind_it_by_the_margin(self):
        surface, faces = shell(1.0)
        points = np.array([[1.4, 1.0, 0.0], [0.0, 1.0, 1.4]])
        moved, hidden = underbody.shrink_inside(points, self.axis(points), surface, faces, margin=0.05)
        assert hidden.all()
        assert np.linalg.norm(moved[:, [0, 2]], axis=1) == pytest.approx([0.95, 0.95], abs=0.02)

    def test_a_point_already_inside_stays_where_it_is(self):
        surface, faces = shell(1.0)
        points = np.array([[0.6, 1.0, 0.0]])
        moved, hidden = underbody.shrink_inside(points, self.axis(points), surface, faces, margin=0.05)
        assert hidden.all()
        assert moved == pytest.approx(points)

    def test_where_the_surface_has_a_gap_the_point_is_not_hidden_and_takes_its_neighbours_size(self):
        surface, faces = shell(1.0, hole=True)
        points = np.array([[1.4, 1.0, 0.0], [0.0, 1.0, 1.4], [0.0, 1.0, -1.4], [-1.4, 1.0, 0.0]])
        moved, hidden = underbody.shrink_inside(points, self.axis(points), surface, faces, margin=0.05)
        assert hidden.tolist() == [False, True, True, True]
        assert np.linalg.norm(moved[0, [0, 2]]) == pytest.approx(
            0.95, abs=0.03
        )  # not the 1.4 it came with: the body round the gap is 0.95 out

    def test_a_gap_with_no_surface_anywhere_leaves_every_point_as_it_was(self):
        surface, faces = shell(1.0, hole=True)
        points = np.array([[1.4, 1.0, 0.0]])
        moved, hidden = underbody.shrink_inside(points, self.axis(points), surface, faces)
        assert not hidden.any() and moved == pytest.approx(points)

    def test_a_point_is_never_pulled_closer_to_the_axis_than_the_floor(self):
        surface, faces = shell(0.1)
        points = np.array([[0.5, 1.0, 0.0]])
        moved, _ = underbody.shrink_inside(points, self.axis(points), surface, faces, margin=0.05, floor=0.4)
        assert np.linalg.norm(moved[0, [0, 2]]) == pytest.approx(0.2, abs=1e-6)

    def test_many_points_are_handled_in_chunks_with_the_same_answer(self):
        surface, faces = shell(1.0)
        angles = np.linspace(0, 2 * np.pi, 50, endpoint=False)
        points = np.array([[1.5 * np.cos(a), 0.5 + 0.02 * k, 1.5 * np.sin(a)] for k, a in enumerate(angles)])
        a, _ = underbody.shrink_inside(points, self.axis(points), surface, faces, chunk=7)
        b, _ = underbody.shrink_inside(points, self.axis(points), surface, faces, chunk=64)
        assert a == pytest.approx(b)


class TestFit:
    def test_a_bones_vertices_follow_its_scaled_head(self):
        positions = np.array([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]])
        body = underbody.Body(
            positions,
            np.array([[0, 1, 0]]),
            np.array([[1, 0, 0, 0]] * 2),
            np.array([[1.0, 0, 0, 0]] * 2),
            np.array([False, False]),
        )
        donor = np.array([[0.0, 0, 0], [0.0, 1.0, 0]])
        rest = np.array([[0.0, 0, 0], [5.0, 2.0, 0]])
        fitted = underbody.fit_body(body, donor, rest, np.array([1.0, 2.0]))
        assert np.allclose(fitted, [[5.0, 2.0, 0.0], [5.0, 4.0, 0.0]])

    def test_two_bones_blend_by_their_weights(self):
        positions = np.array([[0.0, 1.0, 0.0]])
        body = underbody.Body(
            positions,
            np.array([[0, 0, 0]]),
            np.array([[0, 1, 0, 0]]),
            np.array([[0.5, 0.5, 0, 0]]),
            np.array([False]),
        )
        donor = np.zeros((2, 3))
        rest = np.array([[0.0, 0, 0], [2.0, 0, 0]])
        assert np.allclose(underbody.fit_body(body, donor, rest, np.ones(2)), [[1.0, 1.0, 0.0]])


class TestDonorBody:
    def test_the_triangles_of_the_body_bones_are_taken_with_the_head_and_hands_left_out(self):
        ball = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        positions, triangles = np.asarray(ball.vertices), np.asarray(ball.faces)
        names = ['root', 'hips', 'head', 'leftHand', 'leftUpperLeg']
        bone = np.where(positions[:, 1] > 0.5, 2, np.where(positions[:, 1] < -0.5, 4, 1))
        skin_bones = np.column_stack(
            [bone, np.zeros(len(bone), int), np.zeros(len(bone), int), np.zeros(len(bone), int)]
        )
        skin_weights = np.tile([1.0, 0, 0, 0], (len(bone), 1))
        body = underbody.donor_body(
            positions, triangles, skin_bones, skin_weights, names, lambda p, t, n: (p, t)
        )
        assert len(body.triangles) > 0
        assert not (body.joints[:, 0] == 2).any()  # no head
        assert (body.group[body.joints[:, 0] == 4] == 2).all() and (
            body.group[body.joints[:, 0] == 1] == 0
        ).all()  # thighs and the trunk
        assert len(body.positions) == len(body.joints) == len(body.weights) == len(body.group)
