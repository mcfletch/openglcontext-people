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
        np.asarray(sphere.vertices, float) + [0.0, 1.5, 0.0], np.asarray(sphere.faces), np.zeros((len(sphere.vertices), 2)), 0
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
        wanted[index] = 1.1 * placed + [0.02, -0.5, 0.1] + 0.004 * np.sin(40 * placed)  # a larger head, moved, and uneven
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
        wanted[index, 2] += np.random.default_rng(4).normal(scale=0.03, size=len(index))  # a landmark depth that is noise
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
        front = np.stack(np.meshgrid(np.linspace(-0.1, 0.1, 30), np.linspace(0.6, 0.8, 30)), -1).reshape(-1, 2)
        sheet = np.column_stack([front, np.zeros(len(front))])
        behind = sheet + [0.0, 0.0, -0.3]
        painter = object.__new__(parametric_head.HeadPainter)
        painter.plane, painter.fade = 0.5, 0.04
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
        normals = np.vstack([np.tile([0.0, 0.0, 1.0], (len(sheet), 1)), np.tile([0.0, 0.0, -1.0], (len(behind), 1))])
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


class TestFillByLabel:
    def test_a_texel_no_picture_sees_takes_the_colour_of_its_own_label(self):
        painter, sheet, behind = TestHeadPainter().painter()
        points = np.vstack([sheet, behind])
        normals = np.vstack([np.tile([0.0, 0.0, 1.0], (len(sheet), 1)), np.tile([0.0, 0.0, -1.0], (len(behind), 1))])
        # the front sheet is half label 2 (red) and half label 11; give the label-11 half a green picture by painting it through a second view
        groups = np.concatenate([np.where(sheet[:, 0] < 0, 2, 11), np.full(len(behind), 2)])
        size = parametric_head.PICTURE
        green = np.full((size, size, 3), (20, 200, 20), np.uint8)
        left_half = np.zeros((size, size), bool)
        left_half[:, : size // 2] = True  # the columns of x < 0: x grows with the column
        red_view = painter.views[0]
        painter.views = [
            (red_view[0], red_view[1], red_view[2], red_view[3], red_view[4] & left_half, red_view[5]),
            (red_view[0], red_view[1], red_view[2], green, red_view[4] & ~left_half, red_view[5]),
        ]
        colour, _ = painter(points, normals, groups)
        assert np.allclose(colour[len(sheet) :], (200, 20, 20), atol=1)


class TestChinHeight:
    def test_the_height_is_that_of_the_chin_landmark(self, sphere_head, tmp_path, monkeypatch):
        table = {str(parametric_head.CHIN): [0, 1.0, 0.0, 0.0]}
        path = tmp_path / 'chin.json'
        path.write_text(json.dumps(table))
        monkeypatch.setattr(parametric_head, 'TABLE', path)
        height = parametric_head.chin_height(sphere_head.positions, sphere_head.triangles)
        assert height == pytest.approx(sphere_head.positions[sphere_head.triangles[0, 0], 1])
