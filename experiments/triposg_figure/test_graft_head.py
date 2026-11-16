"""The reduction of the head's open part, which the graft's bridge depends on."""

from __future__ import annotations

import graft_head
import head_graft
import numpy as np
import trimesh


def flared_dome(height):
    """The part above ``height`` of a sphere with a noisy flare below its middle, as a skirt of hair makes one: positions, faces."""
    sphere = trimesh.creation.icosphere(subdivisions=6, radius=1.0)
    positions = np.asarray(sphere.vertices)
    flare = np.clip((0.55 - positions[:, 1]) / 0.4, 0.0, 1.0)
    ripple = 1.0 + 0.3 * np.sin(40 * np.arctan2(positions[:, 0], positions[:, 2]))
    positions = positions * (1.0 + 0.6 * flare * ripple)[:, None]
    return head_graft.slice_open(positions, np.asarray(sphere.faces), height, above=True)


class TestReduceOpenHead:
    def test_the_cut_stays_in_its_plane_and_closed(self):
        positions, faces = flared_dome(0.0)
        reduced_positions, reduced_faces = graft_head.reduce_open_head(positions, faces, 300)
        loops = head_graft.boundary_loops(reduced_faces)
        assert len(loops) == 1
        assert np.abs(reduced_positions[loops[0]][:, 1]).max() < 1e-3

    def test_the_result_has_about_the_triangles_asked_for(self):
        positions, faces = flared_dome(0.0)
        _, reduced_faces = graft_head.reduce_open_head(positions, faces, 1500)
        assert 1000 < len(reduced_faces) < 3000


class TestKeepsCollar:
    def test_a_figure_asks_for_its_collar_in_its_options_and_has_none_without_them(self, tmp_path):
        assert not graft_head.keeps_collar(tmp_path)
        (tmp_path / graft_head.OPTIONS).write_text('{"collar": true}')
        assert graft_head.keeps_collar(tmp_path)
        (tmp_path / graft_head.OPTIONS).write_text('{}')
        assert not graft_head.keeps_collar(tmp_path)
