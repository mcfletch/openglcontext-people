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
        assert (
            face_cameras.residual(points, pixels, *found, size=832) < 8.0
        )  # the skew itself costs a few pixels, the shift must not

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


class TestSilhouettePairs:
    def discs(self, picture_radius):
        rows, columns = np.mgrid[:200, :200]
        return (columns - 100) ** 2 + (rows - 100) ** 2 <= picture_radius**2

    def test_a_mesh_outline_is_paired_with_the_picture_outline_beside_it(self):
        placed, found = face_cameras.silhouette_pairs(self.discs(50), self.discs(56), limit=200)
        assert len(placed) > 20
        assert np.allclose(np.hypot(*(placed - 100).T), 50, atol=2)
        assert np.allclose(np.hypot(*(found - 100).T), 56, atol=2)

    def test_an_outline_beyond_reach_is_not_paired(self):
        placed, _ = face_cameras.silhouette_pairs(self.discs(30), self.discs(70), limit=200)
        assert len(placed) == 0

    def test_points_below_the_limit_row_are_left_out(self):
        placed, found = face_cameras.silhouette_pairs(self.discs(50), self.discs(56), limit=100)
        assert placed[:, 1].max() < 100


class TestYawCamera:
    def scene(self, yaw, pitch_error=0.0):
        rng = np.random.default_rng(3)
        points = rng.normal(size=(200, 3)) * [0.1, 0.12, 0.08]
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
        pixels = 416 + 1900 * (points @ rotation.T)[:, :2] * [1, -1] + [5.0, 3.0]
        return points, pixels, rotation

    def test_the_turn_of_the_view_is_found_from_a_head_that_is_turned_alone(self):
        points, pixels, rotation = self.scene(np.radians(40))
        found, scale, centre = face_cameras.yaw_camera(points, pixels, 832, np.eye(3))
        assert np.allclose(found, rotation, atol=1e-3)
        assert scale == pytest.approx(1900, rel=1e-3)
        assert face_cameras.residual(points, pixels, found, scale, centre, 832) < 0.1

    def test_the_base_rotation_is_kept_apart_from_the_yaw(self):
        points, pixels, rotation = self.scene(np.radians(-35))
        tilt = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(0.1), -np.sin(0.1)], [0.0, np.sin(0.1), np.cos(0.1)]])
        pixels = 416 + 1900 * (points @ (rotation @ tilt).T)[:, :2] * [1, -1] + [5.0, 3.0]
        found, scale, centre = face_cameras.yaw_camera(points, pixels, 832, tilt)
        assert np.allclose(found, rotation @ tilt, atol=1e-3)

    def test_the_search_stays_within_the_limits_given(self):
        points, pixels, _ = self.scene(np.radians(40))
        found, _, _ = face_cameras.yaw_camera(points, pixels, 832, np.eye(3), limits=(-70.0, -25.0))
        assert -70.5 <= np.degrees(np.arctan2(found[2][0], found[2][2])) <= -24.5


class TestWarp:
    def pairs(self):
        rng = np.random.default_rng(5)
        placed = rng.uniform(100, 900, size=(60, 2))
        return placed, placed + [12.0, -7.0]

    def test_a_picture_shifted_by_the_pairs_is_read_shifted(self):
        placed, found = self.pairs()
        read, smoothing = face_cameras.warp_field(placed, found, (1024, 1024))
        middle = read[32, 32]
        assert middle == pytest.approx(np.array([32 * 1023 / 63, 32 * 1023 / 63]) + [12.0, -7.0], abs=1.0)
        assert smoothing == 0.0

    def test_a_landmark_far_from_the_others_is_dropped(self):
        placed, found = self.pairs()
        found = found.copy()
        found[0] += [150.0, 150.0]
        read, _ = face_cameras.warp_field(placed, found, (1024, 1024))
        column, row = int(round(placed[0][0] / 1023 * 63)), int(round(placed[0][1] / 1023 * 63))
        lattice = np.array([column, row]) * 1023 / 63
        assert read[row, column] - lattice == pytest.approx(
            [12.0, -7.0], abs=15.0
        )  # the lattice point nearest it, not carried 150 px off

    def test_a_mapping_that_would_fold_is_smoothed_until_it_does_not(self):
        placed = np.array(
            [[300.0, 300.0], [320.0, 300.0], [700.0, 700.0], [100, 900], [900, 100], [900, 900], [100, 100]]
        )
        found = placed.copy()
        found[1] = [280.0, 300.0]  # a neighbour that crosses its partner
        read, smoothing = face_cameras.warp_field(placed, found, (1024, 1024))
        step = 1023 / 63
        d_column, d_row = np.gradient(read, axis=1) / step, np.gradient(read, axis=0) / step
        area = d_column[..., 0] * d_row[..., 1] - d_column[..., 1] * d_row[..., 0]
        assert area.min() > 0.3

    def test_the_picture_is_resampled_through_the_mapping(self):
        placed, found = self.pairs()
        picture = np.zeros((1024, 1024), np.uint8)
        picture[500:600, 512:612] = 255
        out = face_cameras.warp_picture(picture, placed, found)
        # a point of the mesh at (c, r) takes the picture at (c + 12, r - 7): the block appears 12 px left and 7 px lower
        assert out[550 + 7, 562 - 12] == 255
        assert out[550 + 7, 562 + 80] == 0


class TestRefineAlignment:
    def scene(self):
        from scipy.ndimage import gaussian_filter

        size = 416
        rng = np.random.default_rng(2)
        texture = np.zeros((size, size))
        rows, columns = rng.integers(20, size - 20, (2, 160))
        texture[rows, columns] = rng.uniform(0.5, 1.0, 160)  # scattered spots, each its own landmark to match
        texture = gaussian_filter(texture, 4.0)
        texture = (texture - texture.min()) / np.ptp(texture)
        lit = np.dstack([texture] * 3)
        picture = np.roll(texture, 6, axis=1)  # the picture lies six pixels to the right of the render
        angles = np.linspace(0.0, 2 * np.pi, 36, endpoint=False)
        oval = np.column_stack([208 + 60 * np.cos(angles), 190 + 70 * np.sin(angles)])
        covered = np.ones((size, size), bool)
        return lit, covered, (np.dstack([picture] * 3) * 255).astype(np.uint8), oval

    def test_the_correction_is_made_beside_the_face_and_not_far_from_it(self):
        lit, covered, picture, oval = self.scene()
        field, _, _ = face_cameras.refine_alignment(lit[..., 0] * 255, covered, picture, 400.0, oval)
        assert field is not None
        row, near, far = 190, 208 + 85, 40  # beside the face's oval, and in the corner of the picture
        assert abs(field[row, near, 0]) > 3.0
        assert abs(field[row, far, 0]) < 1.0
