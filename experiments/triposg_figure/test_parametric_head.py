"""Tests for ``parametric_head``: the similarity, the landmark fit on a synthetic head, the landmark table and the options that mark a figure."""

from __future__ import annotations

import json

import numpy as np
import parametric_head
import pytest
import trimesh
from scipy.spatial import cKDTree


def rotation_about(axis: str, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return {
        'y': np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        'z': np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


class TestBarycentric:
    def test_recovers_the_weights_of_a_point_in_a_triangle(self):
        corners = np.array([[[0.0, 0, 0], [2.0, 0, 0], [0.0, 3, 0]]])
        weights = np.array([0.2, 0.5, 0.3])
        point = weights @ corners[0]
        assert np.allclose(parametric_head.barycentric(point[None], corners)[0], weights)


class TestSimilarity:
    def test_recovers_a_known_transform(self):
        rng = np.random.default_rng(1)
        source = rng.normal(size=(60, 3))
        rotation = rotation_about('y', 0.3) @ rotation_about('z', -0.2)
        target = 1.7 * source @ rotation.T + np.array([0.1, -0.2, 0.4])
        scale, found, shift = parametric_head.similarity(source, target)
        assert scale == pytest.approx(1.7, rel=1e-6)
        assert np.allclose(found, rotation, atol=1e-6)
        assert np.allclose(shift, [0.1, -0.2, 0.4], atol=1e-6)

    def test_a_far_outlier_is_discounted(self):
        rng = np.random.default_rng(2)
        source = rng.normal(size=(80, 3))
        target = 1.2 * source + 0.5
        target[0] += 30.0
        scale, rotation, shift = parametric_head.similarity(source, target)
        assert scale == pytest.approx(1.2, rel=1e-2)
        assert np.allclose(rotation, np.eye(3), atol=1e-2)


@pytest.fixture
def sphere_head(tmp_path, monkeypatch):
    """A sphere standing for the base head, with a landmark table of 120 points on its triangles."""
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.1)
    head = parametric_head.HeadMesh(
        np.asarray(sphere.vertices, float) + [0.0, 1.5, 0.0],
        np.asarray(sphere.faces),
        np.zeros((len(sphere.vertices), 2)),
        0,
    )
    chosen = np.random.default_rng(3).choice(len(head.triangles), 120, replace=False)
    table = {str(i): [int(t), 1 / 3, 1 / 3, 1 / 3] for i, t in enumerate(chosen)}
    path = tmp_path / 'table.json'
    path.write_text(json.dumps(table))
    monkeypatch.setattr(parametric_head, 'TABLE', path)
    return head


class TestFitHead:
    def test_landmarks_land_over_their_targets_in_x_and_y(self, sphere_head):
        index, placed = parametric_head.table_points(sphere_head)
        wanted = np.zeros((parametric_head.LANDMARKS, 3))
        wanted[index] = (
            1.1 * placed + [0.02, -0.5, 0.1] + 0.004 * np.sin(40 * placed)
        )  # a larger head, moved, and uneven
        valid = np.zeros(parametric_head.LANDMARKS, bool)
        valid[index] = True
        fitted = parametric_head.fit_head(sphere_head, wanted, valid)
        _, after = parametric_head.table_points(
            parametric_head.HeadMesh(fitted, sphere_head.triangles, sphere_head.uv, 0)
        )
        assert np.abs(after[:, :2] - wanted[index][:, :2]).max() < 2e-3

    def test_the_depth_of_the_base_head_is_kept(self, sphere_head):
        index, placed = parametric_head.table_points(sphere_head)
        wanted = np.zeros((parametric_head.LANDMARKS, 3))
        wanted[index] = placed
        wanted[index, 2] += np.random.default_rng(4).normal(
            scale=0.03, size=len(index)
        )  # a landmark depth that is noise
        valid = np.zeros(parametric_head.LANDMARKS, bool)
        valid[index] = True
        fitted = parametric_head.fit_head(sphere_head, wanted, valid)
        _, after = parametric_head.table_points(
            parametric_head.HeadMesh(fitted, sphere_head.triangles, sphere_head.uv, 0)
        )
        assert np.corrcoef(after[:, 2], placed[:, 2])[0, 1] > 0.95
        assert float(np.std(after[:, 2] - wanted[index][:, 2])) > 0.02

    def test_landmarks_that_are_not_valid_are_left_out(self, sphere_head):
        index, placed = parametric_head.table_points(sphere_head)
        wanted = np.zeros((parametric_head.LANDMARKS, 3))
        wanted[index] = placed
        wanted[index[0]] += 5.0  # a landmark far off the body
        valid = np.zeros(parametric_head.LANDMARKS, bool)
        valid[index] = True
        valid[index[0]] = False
        fitted = parametric_head.fit_head(sphere_head, wanted, valid)
        assert np.abs(fitted - sphere_head.positions).max() < 1e-2


class TestWriteText:
    def test_writes_and_leaves_no_staged_file(self, tmp_path):
        target = tmp_path / 'options.json'
        parametric_head.write_text(target, '{"a": 1}')
        assert json.loads(target.read_text()) == {'a': 1}
        assert [p.name for p in tmp_path.iterdir()] == ['options.json']


class TestHasPainter:
    def test_needs_the_option_and_the_cameras(self, tmp_path):
        assert not parametric_head.has_painter(tmp_path)
        (tmp_path / parametric_head.OPTIONS).write_text(json.dumps({'parametric': True}))
        assert not parametric_head.has_painter(tmp_path)
        (tmp_path / 'face_cameras.json').write_text('{}')
        assert parametric_head.has_painter(tmp_path)
        (tmp_path / parametric_head.OPTIONS).write_text(json.dumps({'collar': True}))
        assert not parametric_head.has_painter(tmp_path)


class TestBaseHead:
    def test_the_landmark_table_lies_on_the_base_head(self):
        try:
            head = parametric_head.head_mesh(0.0)
        except FileNotFoundError:
            pytest.skip('the MakeHuman data is not installed')
        index, points = parametric_head.table_points(head)
        assert len(index) > 450
        low, high = head.positions.min(axis=0), head.positions.max(axis=0)
        assert (points >= low - 1e-6).all() and (points <= high + 1e-6).all()

    def test_a_male_head_has_the_same_triangles_as_a_female_one(self):
        try:
            female, male = parametric_head.head_mesh(0.0), parametric_head.head_mesh(1.0, 0.9)
        except FileNotFoundError:
            pytest.skip('the MakeHuman data is not installed')
        assert np.array_equal(female.triangles, male.triangles)
        assert not np.allclose(female.positions, male.positions)


class TestHeadPainter:
    def painter(self):
        """A painter over a flat head of two sheets: one facing a single red picture, one behind it that no picture sees."""
        size = parametric_head.PICTURE
        front = np.stack(np.meshgrid(np.linspace(-0.1, 0.1, 30), np.linspace(0.6, 0.8, 30)), -1).reshape(
            -1, 2
        )
        sheet = np.column_stack([front, np.zeros(len(front))])
        behind = sheet + [0.0, 0.0, -0.3]
        painter = object.__new__(parametric_head.HeadPainter)
        painter.plane, painter.fade = 0.5, 0.04
        painter.brow = -10.0  # everything is above the brow: one kind
        painter.surface = cKDTree(np.vstack([sheet, behind]))
        picture = np.full((size, size, 3), (200, 20, 20), np.uint8)
        seen = np.ones((size, size), bool)
        painter.views = [(np.eye(3), 1000.0, np.array([0.0, 0.7]), picture, seen, np.zeros((size, size)))]
        return painter, sheet, behind

    def test_a_texel_a_picture_sees_takes_its_colour(self):
        painter, sheet, _ = self.painter()
        colour, weight = painter(sheet, np.tile([0.0, 0.0, 1.0], (len(sheet), 1)))
        assert np.allclose(colour, (200, 20, 20), atol=1)
        assert (weight > 0.99).all()

    def test_a_texel_no_picture_sees_takes_the_colour_of_those_round_it(self):
        painter, sheet, behind = self.painter()
        points = np.vstack([sheet, behind])
        normals = np.vstack(
            [np.tile([0.0, 0.0, 1.0], (len(sheet), 1)), np.tile([0.0, 0.0, -1.0], (len(behind), 1))]
        )
        colour, weight = painter(points, normals)
        assert np.allclose(colour[len(sheet) :], (200, 20, 20), atol=1)
        assert (weight[len(sheet) :] > 0.99).all()

    def test_a_texel_off_the_head_or_below_the_neck_plane_gets_no_weight(self):
        painter, sheet, _ = self.painter()
        far = sheet + [0.0, 0.0, 0.05]
        assert (painter(far, np.tile([0.0, 0.0, 1.0], (len(far), 1)))[1] == 0).all()
        low = sheet - [0.0, 0.5, 0.0]
        painter.surface = cKDTree(low)
        assert (painter(low, np.tile([0.0, 0.0, 1.0], (len(low), 1)))[1] == 0).all()


class TestObliqueTexels:
    def test_a_picture_paints_a_texel_at_forty_degrees_and_not_at_seventy_five(self):
        painter, sheet, _ = TestHeadPainter().painter()
        near = np.tile([0.0, np.sin(np.radians(40)), np.cos(np.radians(40))], (len(sheet), 1))
        oblique = np.tile([0.0, np.sin(np.radians(75)), np.cos(np.radians(75))], (len(sheet), 1))
        colour, weight = painter(sheet, near)
        assert (weight > 0.9).all() and np.allclose(colour, (200, 20, 20), atol=1)
        assert (painter(sheet, oblique)[1] == 0).all()  # nothing is seen, so nothing is filled from


class TestRelabelHead:
    def test_clothing_faces_on_the_head_above_the_neck_become_hair_and_the_collar_does_not(self, tmp_path):
        head = trimesh.creation.icosphere(subdivisions=3, radius=0.1)
        head.apply_translation([0.0, 1.0, 0.0])
        collar = trimesh.creation.icosphere(subdivisions=2, radius=0.14)  # stands 4 cm off the head's surface
        collar.apply_translation([0.0, 1.0, 0.0])
        figure = trimesh.util.concatenate([head, collar])
        head.export(tmp_path / 'head.glb')
        figure.export(tmp_path / 'figure_head.glb')
        (tmp_path / 'graft.json').write_text(json.dumps({'plane': 0.95}))
        np.save(tmp_path / 'face_labels_head.npy', np.full(len(figure.faces), 4, np.uint8))
        changed = parametric_head.relabel_head(tmp_path)
        found = np.load(tmp_path / 'face_labels_head.npy')
        middle = np.asarray(figure.vertices)[np.asarray(figure.faces)].mean(axis=1)
        on_head = np.arange(len(figure.faces)) < len(head.faces)
        above = middle[:, 1] > 0.95
        assert (found[on_head & above] == parametric_head.HAIR_LABEL).all()
        assert (found[on_head & ~above] == 4).all()
        assert (found[~on_head] == 4).all()
        assert changed == int((on_head & above).sum()) > 0


class TestHullPush:
    def cameras(self, radius):
        size = parametric_head.PICTURE
        rows, columns = np.mgrid[:size, :size]
        disc = (columns - size / 2) ** 2 + (rows - size / 2) ** 2 <= (
            1000.0 * radius
        ) ** 2  # a disc in a picture at 1000 pixels a metre
        front = np.eye(3)
        side = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        return [(front, 1000.0, np.zeros(2), disc), (side, 1000.0, np.zeros(2), disc)]

    def test_vertices_go_out_to_the_silhouette_of_every_picture(self):
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.1)
        positions, triangles = np.asarray(sphere.vertices), np.asarray(sphere.faces)
        pushed = parametric_head.hull_push(positions, triangles, self.cameras(0.14), np.ones(len(positions)))
        radius = np.linalg.norm(pushed, axis=1)
        assert (
            abs(float(np.median(radius)) - 0.14) < 0.012
        )  # a step, 3 mm, and the 0.04 of room does not reach the 0.05 limit

    def test_the_push_is_limited_and_a_zero_weight_leaves_a_vertex_where_it_is(self):
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.1)
        positions, triangles = np.asarray(sphere.vertices), np.asarray(sphere.faces)
        far = parametric_head.hull_push(positions, triangles, self.cameras(0.3), np.ones(len(positions)))
        assert np.linalg.norm(far, axis=1).max() <= 0.1 + parametric_head.HULL_REACH + 1e-6
        held = parametric_head.hull_push(positions, triangles, self.cameras(0.14), np.zeros(len(positions)))
        assert np.allclose(held, positions)

    def test_a_vertex_already_outside_a_picture_is_not_moved(self):
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.1)
        positions, triangles = np.asarray(sphere.vertices), np.asarray(sphere.faces)
        pushed = parametric_head.hull_push(positions, triangles, self.cameras(0.08), np.ones(len(positions)))
        assert (
            abs(float(np.median(np.linalg.norm(pushed, axis=1))) - 0.1) < 1e-4
        )  # most of the sphere is outside the 8 cm discs and stays


class TestHullWeight:
    def test_the_face_and_everything_below_the_brow_take_no_push_and_the_back_and_top_take_it_all(self):
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.1)
        positions, triangles = np.asarray(sphere.vertices), np.asarray(sphere.faces)
        weight = parametric_head.hull_weight(positions, triangles, 0.0, np.array([0.0, 0.0, 1.0]))
        facing = positions[:, 2] / 0.1
        assert (weight[positions[:, 1] < 0] == 0).all()  # below the brow
        assert (weight[(facing > 0.4) & (positions[:, 1] > 0)] == 0).all()  # a forehead
        assert weight[(facing < -0.2) & (positions[:, 1] > 0.06)].min() == pytest.approx(
            1.0
        )  # the back of the skull


class TestFineDetail:
    def test_a_colour_that_varies_slowly_has_no_detail_and_one_that_varies_fast_has_all_of_it(self):
        rng = np.random.default_rng(5)
        points = rng.uniform(0.0, 0.2, size=(3000, 3))
        slow = np.tile((points[:, :1] * 500.0), (1, 3))
        assert np.abs(parametric_head.fine_detail(points, slow)).mean() < 6.0
        noise = rng.normal(scale=20.0, size=(3000, 3))
        found = parametric_head.fine_detail(points, noise)
        assert np.corrcoef(found.ravel(), noise.ravel())[0, 1] > 0.9

    def test_the_painter_lays_the_detail_of_the_baked_colour_on_the_fill(self):
        painter, sheet, behind = TestHeadPainter().painter()
        points = np.vstack([sheet, behind])
        normals = np.vstack(
            [np.tile([0.0, 0.0, 1.0], (len(sheet), 1)), np.tile([0.0, 0.0, -1.0], (len(behind), 1))]
        )
        stripes = np.where((np.arange(len(points)) % 2 == 0)[:, None], 40.0, -40.0) * np.ones((1, 3))
        baked = np.full((len(points), 3), 100.0) + stripes
        smooth, _ = painter(points, normals)
        detailed, _ = painter(points, normals, baked)
        assert (
            np.std(detailed[len(sheet) :] - smooth[len(sheet) :]) > 10.0
        )  # the unseen sheet shows the stripes
        assert np.allclose(detailed[: len(sheet)], smooth[: len(sheet)])  # the seen sheet does not


class TestHullPushSeams:
    def test_the_two_sides_of_a_split_vertex_move_together(self):
        sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.1)
        positions, triangles = np.asarray(sphere.vertices), np.asarray(sphere.faces)
        # split every vertex along one meridian into a copy for each side, as the base mesh's texture seams do
        left = positions[:, 0] < 0
        split = np.vstack([positions, positions[left]])
        copy = np.full(len(positions), -1)
        copy[left] = np.arange(len(positions), len(split))
        moved = triangles.copy()
        use = (positions[triangles][:, :, 0].mean(axis=1) < 0)[:, None] & left[triangles]
        moved = np.where(use, copy[triangles], triangles)
        cameras = TestHullPush().cameras(0.14)
        pushed = parametric_head.hull_push(split, moved, cameras, np.ones(len(split)))
        assert np.allclose(
            pushed[: len(positions)][left], pushed[len(positions) :]
        )  # a vertex and its copy end at one place


class TestDiffuseKinds:
    def test_a_point_takes_its_colour_from_seen_points_of_its_own_kind(self):
        rng = np.random.default_rng(8)
        points = rng.uniform(0.0, 0.1, size=(600, 3))
        kinds = (points[:, 1] > 0.05).astype(int)
        seen = rng.uniform(size=600) < 0.5
        colour = np.where(kinds[:, None] == 1, 200.0, 20.0) * np.ones(
            (1, 3)
        )  # the upper kind is light, the lower dark
        colour[~seen] = 0.0
        filled = parametric_head.diffuse(points, colour, seen, ~seen, kinds)
        assert np.allclose(filled[~seen & (kinds == 1)], 200.0, atol=1.0)
        assert np.allclose(filled[~seen & (kinds == 0)], 20.0, atol=1.0)


class TestDonorDetail:
    def test_unseen_points_take_the_stripes_of_the_seen_ones_beside_them(self):
        rng = np.random.default_rng(9)
        x = rng.uniform(0.0, 0.2, size=3000)
        points = np.column_stack([x, rng.uniform(0.0, 0.1, size=3000), np.zeros(3000)])
        seen = x < 0.12
        stripes = np.where((np.floor(points[:, 1] / 0.005) % 2 == 0)[:, None], 30.0, -30.0) * np.ones((1, 3))
        found = parametric_head.donor_detail(points, 100.0 + stripes, seen, ~seen)
        assert found.shape == (int((~seen).sum()), 3)
        assert np.isfinite(found).all()
        assert found.std() > 15.0  # the stripes, carried to where no stripe is seen
        assert abs(float(found.mean())) < 8.0
