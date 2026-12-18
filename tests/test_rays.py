"""Rays against triangles: which leave a surface through cloth, and every crossing along them."""

import numpy as np
import pytest

from openglcontext_people.rays import blocked, hits

#: One triangle in the plane z = 1, wound so that its front face looks along +z.
POSITIONS = np.array([[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [0.0, 1.0, 1.0]])
TRIANGLES = np.array([[0, 1, 2]])
UP = np.array([[0.0, 0.0, 1.0]])


def test_a_ray_leaving_through_the_front_face_is_blocked():
    assert blocked(np.zeros((1, 3)), UP, POSITIONS, TRIANGLES, reach=2.0).tolist() == [True]


def test_a_ray_meeting_the_back_of_a_triangle_is_not_blocked():
    origin = np.array([[0.0, 0.0, 2.0]])
    assert blocked(origin, -UP, POSITIONS, TRIANGLES, reach=2.0).tolist() == [False]


def test_a_triangle_beyond_reach_or_beside_the_ray_does_not_block():
    assert blocked(np.zeros((1, 3)), UP, POSITIONS, TRIANGLES, reach=0.5).tolist() == [False]
    assert blocked(np.array([[3.0, 0.0, 0.0]]), UP, POSITIONS, TRIANGLES, reach=2.0).tolist() == [False]


def test_a_triangle_a_little_behind_the_origin_blocks_by_the_distance_allowed_behind():
    origin = np.array([[0.0, 0.0, 1.01]])
    assert blocked(origin, UP, POSITIONS, TRIANGLES, reach=1.0, behind=0.02).tolist() == [True]
    assert blocked(origin, UP, POSITIONS, TRIANGLES, reach=1.0, behind=0.005).tolist() == [False]


def test_every_crossing_is_reported_with_its_distance_and_facing():
    both = np.concatenate([POSITIONS, POSITIONS + [0.0, 0.0, 1.0]])
    triangles = np.array([[0, 1, 2], [5, 4, 3]])
    ray, tri, distance, front = hits(np.zeros((1, 3)), UP, both, triangles, reach=3.0)
    order = np.argsort(distance)
    assert ray.tolist() == [0, 0]
    assert distance[order].tolist() == pytest.approx([1.0, 2.0])
    assert front[order].tolist() == [True, False]
    assert tri[order].tolist() == [0, 1]


def test_the_grid_finds_what_a_search_of_every_triangle_finds():
    rng = np.random.default_rng(3)
    centres = rng.uniform(-1.0, 1.0, (400, 3))
    positions = (centres[:, None, :] + rng.normal(0.0, 0.08, (400, 3, 3))).reshape(-1, 3)
    triangles = np.arange(1200).reshape(-1, 3)
    origins = rng.uniform(-1.0, 1.0, (300, 3))
    directions = rng.normal(size=(300, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    ray, tri, distance, _ = hits(origins, directions, positions, triangles, reach=1.5, behind=0.0)
    found = set(zip(ray.tolist(), tri.tolist(), strict=True))
    corners = positions[triangles]
    expected = set()
    for i in range(300):
        for j in range(400):
            a, b, c = corners[j]
            pvec = np.cross(directions[i], c - a)
            det = (b - a) @ pvec
            if abs(det) < 1e-12:
                continue
            tvec = origins[i] - a
            u = tvec @ pvec / det
            v = directions[i] @ np.cross(tvec, b - a) / det
            t = (c - a) @ np.cross(tvec, b - a) / det
            if u >= -1e-6 and v >= -1e-6 and u + v <= 1 + 1e-6 and 0.0 <= t <= 1.5:
                expected.add((i, j))
    assert found == expected and len(expected) > 5
