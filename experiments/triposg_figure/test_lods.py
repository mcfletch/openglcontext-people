"""Reducing a rigged mesh with texture seams, on a sphere split along one."""

import lods
import numpy as np
import pytest
import trimesh


def rigged_sphere():
    ball = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    positions = np.asarray(ball.vertices)
    uv = np.column_stack(
        [np.arctan2(positions[:, 2], positions[:, 0]) / (2 * np.pi) + 0.5, positions[:, 1] * 0.5 + 0.5]
    )
    bones = np.where(positions[:, 1:2] > 0, [[1, 0, 0, 0]], [[2, 0, 0, 0]])
    weights = np.tile([1.0, 0.0, 0.0, 0.0], (len(positions), 1))
    return {
        'positions': positions,
        'normals': positions.copy(),
        'uv': uv,
        'triangles': np.asarray(ball.faces),
        'joints': bones,
        'weights': weights,
    }


class TestReduceRigged:
    def test_the_triangle_count_comes_down_to_the_target_and_the_keys_are_kept(self):
        mesh = rigged_sphere()
        out = lods.reduce_rigged(mesh, 600)
        assert set(out) == set(mesh)
        assert 450 <= len(out['triangles']) <= 700
        assert out['triangles'].max() < len(out['positions'])

    def test_every_array_has_a_row_per_vertex_and_the_normals_are_unit(self):
        out = lods.reduce_rigged(rigged_sphere(), 600)
        count = len(out['positions'])
        for key in ('normals', 'uv', 'joints', 'weights'):
            assert len(out[key]) == count
        assert np.linalg.norm(out['normals'], axis=1) == pytest.approx(1.0)
        assert out['weights'].sum(axis=1) == pytest.approx(1.0)

    def test_the_shape_stays_on_the_sphere_and_the_uv_in_the_atlas(self):
        out = lods.reduce_rigged(rigged_sphere(), 600)
        assert np.abs(np.linalg.norm(out['positions'], axis=1) - 1.0).max() < 0.06
        assert out['uv'].min() >= -0.02 and out['uv'].max() <= 1.02

    def test_a_vertex_keeps_the_bone_of_the_part_it_came_from(self):
        out = lods.reduce_rigged(rigged_sphere(), 600)
        upper = out['positions'][:, 1] > 0.2
        lower = out['positions'][:, 1] < -0.2
        assert (out['joints'][upper, 0] == 1).all()
        assert (out['joints'][lower, 0] == 2).all()

    def test_importance_keeps_triangles_where_it_is_high(self):
        mesh = rigged_sphere()
        importance = np.where(mesh['positions'][:, 1] > 0.5, 20.0, 1.0)
        plain = lods.reduce_rigged(mesh, 500)
        weighted = lods.reduce_rigged(mesh, 500, importance)

        def share(out):
            corners = out['positions'][out['triangles']].mean(axis=1)
            return float((corners[:, 1] > 0.5).mean())

        assert share(weighted) > share(plain)
