"""Tests for the pure helpers of ``dress``."""

import numpy as np
import pytest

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


def test_the_hair_picture_is_tinted_to_the_colour_and_black_keeps_the_assets_own():
    import types
    from dataclasses import dataclass

    import numpy as np
    from PIL import Image

    @dataclass(frozen=True)
    class Stub:
        texture: Image.Image

    def figure():
        return types.SimpleNamespace(parts=[types.SimpleNamespace(name='bob01', garment=Stub(Image.new('RGB', (4, 4), (40, 30, 30)))), types.SimpleNamespace(name='body', garment=Stub(Image.new('RGB', (4, 4), (200, 150, 130))))])

    fair = figure()
    dress.tinted_hair(fair, 'bob01', 'blonde')
    mean = np.asarray(fair.parts[0].garment.texture, float).reshape(-1, 3).mean(0) / 255
    assert mean == pytest.approx([0.82, 0.67, 0.41], abs=0.02)
    assert np.asarray(fair.parts[1].garment.texture)[0, 0].tolist() == [200, 150, 130]
    dark = figure()
    dress.tinted_hair(dark, 'bob01', 'black')
    assert np.asarray(dark.parts[0].garment.texture)[0, 0].tolist() == [40, 30, 30]


def test_tinting_hair_keeps_the_grain_without_blowing_out_a_dark_picture():
    import types
    from dataclasses import dataclass

    import numpy as np
    from PIL import Image

    @dataclass(frozen=True)
    class Stub:
        texture: Image.Image

    grain = np.random.default_rng(0).integers(10, 60, (32, 32, 1)).repeat(3, 2).astype(np.uint8)     # a dark picture with strands in it
    part = types.SimpleNamespace(name='short02', garment=Stub(Image.fromarray(grain)))
    dress.tinted_hair(types.SimpleNamespace(parts=[part]), 'short02', 'white')
    out = np.asarray(part.garment.texture, float) / 255
    assert out.mean() == pytest.approx(0.87, abs=0.06)
    assert (out > 0.99).mean() < 0.05                                      # no flat white patches
    assert out[..., 0].std() > 0.02                                        # the strands are still there
