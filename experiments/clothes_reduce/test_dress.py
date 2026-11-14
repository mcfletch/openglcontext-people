"""Tests for the pure helpers of ``dress``."""

import numpy as np

import dress


def test_cloth_beside_a_hand_takes_the_nearest_body_vertices_that_are_not_in_it():
    P = np.array([[0.0, 0, 0], [0.01, 0, 0], [0.5, 0, 0], [0.6, 0, 0]])
    names = ['chest', 'leftHand', 'leftIndexProximal']
    bones = np.array([[2, 0], [1, 0], [0, 1], [0, 1]])
    weights = np.array([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.7, 0.3]])
    dist, idx = dress.nearest_body(P, bones, weights, names, np.array([[0.0, 0.0, 0.0]]), K=2)
    assert set(idx[0]) == {2, 3} and dist[0][0] == 0.5


def test_a_vertex_whose_edges_tear_takes_its_neighbours_transform():
    import numpy as np

    points = np.array([[float(i), 0.0, 0.0] for i in range(5)])
    triangles = np.array([[i, i + 1, i + 1] for i in range(4)])
    M = np.tile(np.eye(3), (5, 1, 1))
    t = np.zeros((5, 3))
    t[2] = [10.0, 0.0, 0.0]
    fixed_M, fixed_t = dress.repaired(M, t, points, triangles)
    unposed = np.einsum('cji,cj->ci', fixed_M, points - fixed_t)
    assert np.allclose(unposed, points)


def test_transforms_that_agree_are_left_alone():
    import numpy as np

    points = np.array([[float(i), 0.0, 0.0] for i in range(4)])
    triangles = np.array([[0, 1, 1], [1, 2, 2], [2, 3, 3]])
    M = np.tile(np.eye(3), (4, 1, 1))
    t = np.tile([0.0, 1.0, 0.0], (4, 1))
    fixed_M, fixed_t = dress.repaired(M, t, points, triangles)
    assert np.allclose(fixed_M, M) and np.allclose(fixed_t, t)


def test_a_cluster_that_took_another_transform_is_blended_in_along_its_border():
    import numpy as np

    n = 12
    points = np.array([[float(i), 0.0, 0.0] for i in range(n)])
    triangles = np.array([[i, i + 1, i + 1] for i in range(n - 1)])
    M = np.tile(np.eye(3), (n, 1, 1))
    t = np.zeros((n, 3))
    t[4:8] = [3.0, 0.0, 0.0]

    def worst(M, t):
        out = np.einsum('cji,cj->ci', M, points - t)
        return float((np.linalg.norm(np.diff(out, axis=0), axis=1)).max())

    fixed_M, fixed_t = dress.repaired(M, t, points, triangles)
    assert worst(M, t) > 3.5 and worst(fixed_M, fixed_t) < 2.0
