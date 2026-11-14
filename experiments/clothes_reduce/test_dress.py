"""Tests for the pure helpers of ``dress``."""
import numpy as np

import dress


def test_cloth_beside_a_hand_takes_the_nearest_body_vertices_that_are_not_in_it():
    P = np.array([[0.0, 0, 0], [0.01, 0, 0], [0.5, 0, 0], [0.6, 0, 0]])
    names = ['chest', 'leftHand', 'leftIndexProximal']
    bones = np.array([[2, 0], [1, 0], [0, 1], [0, 1]]); weights = np.array([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.7, 0.3]])
    dist, idx = dress.nearest_body(P, bones, weights, names, np.array([[0.0, 0.0, 0.0]]), K=2)
    assert set(idx[0]) == {2, 3} and dist[0][0] == 0.5
