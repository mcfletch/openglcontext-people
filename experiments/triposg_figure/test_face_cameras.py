"""Recovering an orthographic camera from 3D points and their pixels."""

import face_cameras
import numpy as np
import pytest


def turned(yaw: float) -> np.ndarray:
    """A rotation about the y axis by ``yaw`` radians (the camera's x', y', z' as rows)."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def scene(yaw: float, scale: float = 400.0, noise: float = 0.0, outliers: int = 0, seed: int = 0):
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(300, 3)) * [0.06, 0.08, 0.05]
    rotation = turned(yaw)
    camera = (points @ rotation.T)[:, :2] * [1.0, -1.0] * scale + 512.0  # (column, row), rows run down
    camera = camera + rng.normal(scale=noise, size=camera.shape)
    camera[:outliers] += rng.uniform(-200, 200, size=(outliers, 2))
    return points, camera, rotation


class TestAffine:
    def test_a_noiseless_camera_is_recovered(self):
        points, pixels, rotation = scene(np.radians(40))
        rotation_found, scale, centre = face_cameras.camera_from_pixels(points, pixels, size=1024)
        assert scale == pytest.approx(400.0, rel=1e-3)
        assert np.allclose(rotation_found, rotation, atol=1e-3)
        assert np.allclose(centre, [0.0, 0.0], atol=1e-3)

    def test_outliers_are_ignored(self):
        points, pixels, rotation = scene(np.radians(-45), noise=0.5, outliers=30)
        rotation_found, scale, _ = face_cameras.camera_from_pixels(points, pixels, size=1024)
        assert scale == pytest.approx(400.0, rel=0.02)
        assert np.abs(rotation_found - rotation).max() < 0.03

    def test_the_viewing_axis_points_at_the_camera(self):
        points, pixels, _ = scene(np.radians(45))
        rotation_found, _, _ = face_cameras.camera_from_pixels(points, pixels, size=1024)
        axis = rotation_found[2]  # the direction from the mesh towards the camera
        assert axis[0] > 0.6 and axis[2] > 0.6  # yawed by 45 degrees from +z

    def test_points_far_from_the_origin_with_a_slightly_skewed_picture_still_fit(self):
        """Making the camera orthonormal must not move its shift away from the points: a face is 0.8 units up the figure."""
        rng = np.random.default_rng(2)
        points = rng.normal(size=(300, 3)) * [0.04, 0.05, 0.02] + [0.05, 0.8, 0.1]
        rotation = turned(np.radians(45))
        pixels = (points @ rotation.T)[:, :2] * [1.0, -1.0] * 1800.0
        pixels[:, 1] *= 1.03  # a picture a few per cent taller than it is wide, as a generated one can be
        pixels += 416.0 + rng.normal(scale=0.5, size=pixels.shape)
        found = face_cameras.camera_from_pixels(points, pixels, size=832)
        assert face_cameras.residual(points, pixels, *found, size=832) < 8.0  # the skew itself costs a few pixels, the shift must not

    def test_the_residual_is_reported_in_pixels(self):
        points, pixels, rotation = scene(np.radians(20), noise=1.0)
        found = face_cameras.camera_from_pixels(points, pixels, size=1024)
        residual = face_cameras.residual(points, pixels, *found, size=1024)
        assert 0.5 < residual < 2.0


class TestPlausible:
    @pytest.mark.parametrize(
        ('view', 'yaw', 'expected'),
        [('restore', 3.0, True), ('restore', 25.0, False), ('left', 44.0, True), ('left', -28.0, False), ('left', 15.0, False),
         ('right', -48.0, True), ('right', 40.0, False), ('right', -85.0, False)],
    )  # fmt: skip
    def test_a_view_must_be_turned_the_way_it_was_asked_for(self, view, yaw, expected):
        assert face_cameras.plausible(view, yaw) is expected
