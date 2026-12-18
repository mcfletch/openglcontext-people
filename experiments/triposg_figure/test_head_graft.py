"""Joining a head mesh to a body mesh at a plane, on tubes and spheres with known answers."""

import head_graft
import numpy as np
import pytest
import trimesh


def tube(radius, low, high, sides=24, rings=6):
    """An open tube along y from ``low`` to ``high``, faces turned outwards, as (positions, faces)."""
    angles = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    heights = np.linspace(low, high, rings)
    positions = np.array([[radius * np.cos(a), y, radius * np.sin(a)] for y in heights for a in angles])
    faces = []
    for r in range(rings - 1):
        for s in range(sides):
            a, b = r * sides + s, r * sides + (s + 1) % sides
            c, d = a + sides, b + sides
            faces += [(a, c, b), (b, c, d)]
    return positions, np.array(faces)


def outward(positions, faces):
    """The share of faces whose normal points away from the y axis."""
    triangle = positions[faces]
    normal = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    centre = triangle.mean(axis=1)
    return float((np.einsum('ij,ij->i', normal, centre * [1, 0, 1]) > 0).mean())


class TestSlice:
    def test_the_part_above_the_plane_ends_on_it(self):
        positions, faces = tube(1.0, 0.0, 1.0)
        kept_positions, kept_faces = head_graft.slice_open(positions, faces, 0.43, above=True)
        used = kept_positions[np.unique(kept_faces)]
        assert used[:, 1].min() == pytest.approx(0.43)
        assert used[:, 1].max() == pytest.approx(1.0)

    def test_the_part_below_is_the_other_side(self):
        positions, faces = tube(1.0, 0.0, 1.0)
        kept_positions, kept_faces = head_graft.slice_open(positions, faces, 0.43, above=False)
        used = kept_positions[np.unique(kept_faces)]
        assert used[:, 1].max() == pytest.approx(0.43)

    def test_a_cut_keeps_the_winding(self):
        positions, faces = tube(1.0, 0.0, 1.0)
        kept_positions, kept_faces = head_graft.slice_open(positions, faces, 0.43, above=True)
        assert outward(kept_positions, kept_faces) == 1.0

    def test_the_cut_is_one_loop_in_the_plane(self):
        positions, faces = tube(1.0, 0.0, 1.0)
        kept_positions, kept_faces = head_graft.slice_open(positions, faces, 0.43, above=True)
        loops = [
            loop
            for loop in head_graft.boundary_loops(kept_faces)
            if np.allclose(kept_positions[loop][:, 1], 0.43)
        ]
        assert len(loops) == 1
        assert len(loops[0]) >= 24  # every column of the tube is crossed


class TestBridge:
    def joined(self, upper_radius):
        """A tube cut at y = 0.5, its upper half replaced by a tube of ``upper_radius`` and bridged: (positions, faces)."""
        body = tube(1.0, 0.0, 1.0)
        head = tube(upper_radius, 0.0, 1.0)
        high_p, high_f = head_graft.slice_open(*head, 0.5, above=True)
        low_p, low_f = head_graft.slice_open(*body, 0.5, above=False)
        positions = np.vstack([low_p, high_p])
        faces = np.vstack([low_f, high_f + len(low_p)])
        flat = lambda loop: np.allclose(positions[loop][:, 1], 0.5)  # noqa: E731 the cut loops are the ones in the plane
        low = next(loop for loop in head_graft.boundary_loops(low_f) if flat(loop))
        high = next(
            loop + len(low_p) for loop in head_graft.boundary_loops(high_f) if flat(loop + len(low_p))
        )
        return positions, np.vstack([faces, head_graft.bridge(positions, high, low)])

    def test_a_bridge_between_equal_loops_closes_the_surface_with_consistent_winding(self):
        positions, faces = self.joined(1.0)
        mesh = trimesh.Trimesh(positions, faces, process=False)
        mesh.merge_vertices()
        assert mesh.is_winding_consistent
        assert len(mesh.faces) == len(faces)

    def test_the_two_ends_of_the_result_are_the_only_open_boundaries(self):
        positions, faces = self.joined(0.8)
        assert len(head_graft.boundary_loops(faces)) == 2

    def test_a_narrower_head_is_bridged_with_triangles_between_the_loops(self):
        positions, faces = self.joined(0.8)
        mesh = trimesh.Trimesh(positions, faces, process=False)
        assert mesh.is_winding_consistent


class TestGraft:
    def test_the_graft_takes_the_body_below_and_the_head_above_and_reports_loops(self):
        body = tube(1.0, 0.0, 1.0)
        head = tube(0.95, 0.0, 2.0, rings=9)
        positions, faces, report = head_graft.graft(body, head, 0.5, lambda p, f: (p, f))
        used = positions[np.unique(faces)]
        assert used[:, 1].min() == pytest.approx(0.0)
        assert used[:, 1].max() == pytest.approx(2.0)  # the head's top, not the body's
        assert report == {'body_loops': 1, 'head_loops': 1, 'unmatched': {'body': 0, 'head': 0}}
        assert len(head_graft.boundary_loops(faces)) == 2

    def test_a_loop_with_no_partner_within_reach_is_closed_by_a_fan(self):
        body = tube(1.0, 0.0, 1.0)
        head_positions, head_faces = tube(0.3, 0.0, 2.0, rings=9)
        head = (head_positions + [3.0, 0.0, 0.0], head_faces)  # a tube elsewhere: its cut has no partner
        positions, faces, report = head_graft.graft(body, head, 0.5, lambda p, f: (p, f), reach=0.15)
        assert report['unmatched'] == {'body': 1, 'head': 1}
        assert len(head_graft.boundary_loops(faces)) == 2  # the far ends of the two tubes


class TestCollar:
    def body(self):
        """A neck tube of radius 1 and, round it, a collar tube of radius 2 that rises past the cut: positions, faces, a boolean per face of the collar."""
        neck_positions, neck_faces = tube(1.0, 0.0, 1.0)
        collar_positions, collar_faces = tube(2.0, 0.2, 1.4, rings=7)
        positions = np.vstack([neck_positions, collar_positions])
        faces = np.vstack([neck_faces, collar_faces + len(neck_positions)])
        garment = np.zeros(len(faces), bool)
        garment[len(neck_faces) :] = True
        return positions, faces, garment

    def test_a_garment_beyond_the_neck_above_the_cut_and_below_the_chin_is_a_collar(self):
        positions, faces, garment = self.body()
        found = head_graft.collar_faces(positions, faces, garment, 0.5, 1.2, np.array([0.0, 0.0]), 1.5)
        assert found[garment].any() and not found[~garment].any()
        assert positions[faces][found][:, :, 1].mean(axis=1).max() < 1.2

    def test_the_collar_rises_past_the_cut_where_it_is_kept_and_is_cut_off_where_it_is_not(self):
        positions, faces, garment = self.body()
        head = tube(0.95, 0.0, 2.0, rings=9)
        keep = head_graft.collar_faces(positions, faces, garment, 0.5, 1.2, np.array([0.0, 0.0]), 1.5)
        kept_positions, _, _ = head_graft.graft((positions, faces), head, 0.5, lambda p, f: (p, f), keep=keep)
        cut_positions, _, _ = head_graft.graft((positions, faces), head, 0.5, lambda p, f: (p, f))
        high = lambda q: ((np.hypot(q[:, 0], q[:, 2]) > 1.9) & (q[:, 1] > 0.9)).any()  # noqa: E731
        assert high(kept_positions) and not high(cut_positions)

    def test_the_head_faces_that_are_collar_are_found_by_their_place(self):
        positions, faces = tube(2.0, 0.2, 1.4, rings=7)
        zone = head_graft.collar_zone(positions, faces, 0.8, np.array([0.0, 0.0]), 1.5)
        assert zone.any() and not zone.all()
        assert positions[faces][zone][:, :, 1].mean(axis=1).max() < 0.8


class TestQuietestPlane:
    def test_a_height_crossing_one_loop_is_chosen_over_one_crossing_two(self):
        body = tube(1.0, 0.0, 1.0)
        hair_positions, hair_faces = tube(0.2, 0.55, 0.8)
        hair_positions = hair_positions + [2.0, 0.0, 0.0]  # a second piece of the body, apart from the first
        positions = np.vstack([body[0], hair_positions])
        faces = np.vstack([body[1], hair_faces + len(body[0])])
        assert head_graft.quietest_plane(positions, faces, np.array([0.7, 0.6, 0.45])) == pytest.approx(0.45)

    def test_of_equally_quiet_heights_the_highest_is_chosen(self):
        positions, faces = tube(1.0, 0.0, 1.0)
        assert head_graft.quietest_plane(positions, faces, np.array([0.3, 0.7, 0.5])) == pytest.approx(0.7)


class TestRegister:
    def test_a_scaled_moved_copy_of_the_surface_is_found(self):
        body = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        head = trimesh.Trimesh(body.vertices * 4.0 - [1.0, 2.0, 0.5], body.faces, process=False)
        scale, rotation, shift, error = head_graft.register(
            head, body, np.zeros(3), 1.5, samples=4000, starts=7
        )
        assert scale == pytest.approx(0.25, rel=0.02)
        assert error < 0.02
        moved = scale * np.asarray(head.vertices) @ rotation.T + shift
        assert np.abs(np.linalg.norm(moved, axis=1) - 1.0).max() < 0.05


class TestPaths:
    def test_the_grafted_figure_is_preferred_where_it_exists(self, tmp_path):
        assert head_graft.figure_path(tmp_path).name == 'figure.glb'
        assert head_graft.labels_path(tmp_path).name == 'face_labels.npy'
        (tmp_path / 'figure_head.glb').write_bytes(b'')
        assert head_graft.figure_path(tmp_path).name == 'figure_head.glb'
        assert head_graft.labels_path(tmp_path).name == 'face_labels_head.npy'


class TestSmoothRegion:
    def noisy_ball(self):
        ball = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        positions = np.asarray(ball.vertices).copy()
        rng = np.random.default_rng(4)
        positions *= (1.0 + rng.normal(0, 0.05, len(positions)))[:, None]
        return positions, np.asarray(ball.faces)

    def roughness(self, positions, faces):
        radius = np.linalg.norm(positions, axis=1)
        return float(np.std(radius))

    def test_the_selected_vertices_lose_their_noise_without_shrinking(self):
        positions, faces = self.noisy_ball()
        selected = positions[:, 1] > 0.0
        smooth = head_graft.smooth_region(positions, faces, selected, iterations=8)
        before = np.linalg.norm(positions[selected], axis=1)
        after = np.linalg.norm(smooth[selected], axis=1)
        assert after.std() < 0.5 * before.std()
        assert after.mean() == pytest.approx(before.mean(), abs=0.03)

    def test_the_vertices_not_selected_do_not_move(self):
        positions, faces = self.noisy_ball()
        selected = positions[:, 1] > 0.0
        smooth = head_graft.smooth_region(positions, faces, selected, iterations=8)
        assert np.array_equal(smooth[~selected], positions[~selected])
