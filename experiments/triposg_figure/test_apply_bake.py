"""The bookkeeping of apply_bake that needs no window."""

import numpy as np
import pytest

apply_bake = pytest.importorskip('apply_bake', reason='needs an EGL context')


def views(*names):
    return (
        {n: np.zeros((4, 4, 3), np.uint8) for n in names},
        {n: np.ones((4, 4), bool) for n in names},
        {n: object() for n in names},
        {n: np.eye(3) for n in names},
    )


class TestMirroredViews:
    def test_the_missing_side_is_made_from_the_one_present(self):
        photos, masks, cameras, rotations = views('face_restore', 'face_right')
        mirrors = apply_bake.mirrored_views(photos, masks, cameras, rotations, 0.25)
        assert mirrors == {'face_left': 0.25}
        assert photos['face_left'] is photos['face_right']
        assert cameras['face_left'] is cameras['face_right']

    def test_both_sides_present_need_no_mirror(self):
        photos, masks, cameras, rotations = views('face_restore', 'face_left', 'face_right')
        assert apply_bake.mirrored_views(photos, masks, cameras, rotations, 0.0) == {}

    def test_without_a_restored_view_nothing_is_made(self):
        photos, masks, cameras, rotations = views('face_right')
        assert apply_bake.mirrored_views(photos, masks, cameras, rotations, 0.0) == {}
        assert 'face_left' not in photos

    def test_with_neither_side_nothing_is_made(self):
        photos, masks, cameras, rotations = views('face_restore')
        assert apply_bake.mirrored_views(photos, masks, cameras, rotations, 0.0) == {}


class TestDetailCloud:
    def test_the_body_is_sampled_from_raw_glb_with_outward_unit_normals(self, tmp_path):
        import trimesh

        trimesh.creation.icosphere(subdivisions=3, radius=0.5).export(tmp_path / 'raw.glb')
        points, normals = apply_bake.detail_cloud(tmp_path, samples=800)
        assert points.shape == (800, 3) and normals.shape == (800, 3)
        assert np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-4)
        assert (np.einsum('ij,ij->i', normals, points) > 0).mean() > 0.99
        assert np.abs(np.linalg.norm(points, axis=1) - 0.5).max() < 0.03

    def test_a_grafted_head_replaces_the_body_above_the_neck_plane(self, tmp_path):
        import json

        import trimesh

        body = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        body.export(tmp_path / 'raw.glb')
        head = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        head.vertices = head.vertices * 0.5 + [
            0.0,
            2.0,
            0.0,
        ]  # a small sphere above: in the registration's frame this is the head's own
        head.export(tmp_path / 'head.glb')
        (tmp_path / 'figure_head.glb').write_bytes(b'')
        (tmp_path / 'graft.json').write_text(json.dumps({'plane': 0.5}))
        np.savez(tmp_path / 'head_render.npz', scale=1.0, rotation=np.eye(3), shift=np.zeros(3))
        points, _ = apply_bake.detail_cloud(tmp_path, samples=4000)
        assert (points[:, 1] < 0.5).sum() > 100  # the body below the plane
        assert ((points[:, 1] > 0.5) & (points[:, 1] < 1.4)).sum() == 0  # the body's top is gone
        assert (points[:, 1] > 1.4).sum() > 100  # the head's
