"""Moving a generated head's front toward the picture it was modelled from, on a synthetic head with a known answer."""

import conform
import numpy as np
import pytest

SIZE = 832


def camera():
    """Looking down -z, 500 pixels to a unit, the head's centre at the middle of the picture."""
    return np.eye(3), 500.0, np.array([0.0, 0.6]), SIZE


def head(count=4000, seed=3):
    """Points of a unit-ish ball of radius 0.4 centred at y = 0.6, the front toward +z."""
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return 0.4 * direction + [0.0, 0.6, 0.0]


def pairs(points, shift):
    """Landmark pairs over the front half (z > 0.1): where the camera sees each point, and where the picture has it, 1024 pixels across."""
    rotation, scale, centre, size = camera()
    front = points[points[:, 2] > 0.1][::7]
    placed = conform.project(front, rotation, scale, centre, size) * (1024.0 / size)
    return placed, placed + shift


class TestConform:
    def test_a_point_on_the_front_moves_to_where_the_picture_has_it(self):
        points = head()
        placed, wanted = pairs(
            points, np.array([20.0, 0.0])
        )  # the picture is 20 pixels (of 1024) further right
        field = conform.Conform.build(placed, wanted, *camera(), points, plane=0.3, ramp=0.1)
        moved = field.apply(points)
        front = (points[:, 2] > 0.3) & (points[:, 1] > 0.65)
        rotation, scale, centre, size = camera()
        step = (
            conform.project(moved[front], rotation, scale, centre, size)
            - conform.project(points[front], rotation, scale, centre, size)
        ) * (1024.0 / size)
        assert np.median(step[:, 0]) == pytest.approx(20.0, abs=3.0)
        assert np.abs(np.median(step[:, 1])) < 3.0

    def test_the_back_of_the_head_stays(self):
        points = head()
        placed, wanted = pairs(points, np.array([20.0, 0.0]))
        moved = conform.Conform.build(placed, wanted, *camera(), points, plane=0.3, ramp=0.1).apply(points)
        assert np.abs(moved[points[:, 2] < -0.1] - points[points[:, 2] < -0.1]).max() < 1e-9

    def test_nothing_at_or_below_the_neck_plane_moves(self):
        points = head()
        placed, wanted = pairs(points, np.array([20.0, 0.0]))
        moved = conform.Conform.build(placed, wanted, *camera(), points, plane=0.45, ramp=0.1).apply(points)
        low = points[:, 1] <= 0.45
        assert np.abs(moved[low] - points[low]).max() < 1e-9

    def test_depth_is_kept(self):
        points = head()
        placed, wanted = pairs(points, np.array([20.0, 10.0]))
        moved = conform.Conform.build(placed, wanted, *camera(), points, plane=0.3, ramp=0.1).apply(points)
        assert np.allclose(moved[:, 2], points[:, 2])

    def test_pairs_that_agree_move_nothing(self):
        points = head()
        placed, wanted = pairs(points, np.zeros(2))
        moved = conform.Conform.build(placed, wanted, *camera(), points, plane=0.3, ramp=0.1).apply(points)
        assert np.abs(moved - points).max() < 1e-3

    def test_a_field_saved_and_loaded_moves_the_points_alike(self, tmp_path):
        points = head()
        placed, wanted = pairs(points, np.array([20.0, 0.0]))
        field = conform.Conform.build(placed, wanted, *camera(), points, plane=0.3, ramp=0.1)
        field.save(tmp_path / 'conform.npz')
        assert np.allclose(conform.Conform.load(tmp_path / 'conform.npz').apply(points), field.apply(points))

    def test_a_move_is_limited(self):
        points = head()
        placed, wanted = pairs(points, np.array([400.0, 0.0]))  # far beyond a face's own misfit
        field = conform.Conform.build(placed, wanted, *camera(), points, plane=0.3, ramp=0.1, limit=30.0)
        rotation, scale, centre, size = camera()
        step = (
            conform.project(field.apply(points), rotation, scale, centre, size)
            - conform.project(points, rotation, scale, centre, size)
        ) * (1024.0 / size)
        assert np.abs(step).max() <= 30.0 + 1e-6


class TestFromField:
    def field(self, shift):
        """A dense displacement over the camera's picture: ``shift`` (column, row) pixels of the camera's size everywhere inside a window, none outside."""
        field = np.zeros((SIZE, SIZE, 2))
        field[300:540, 300:540] = shift
        return field

    def build(self, shift):
        points = head()
        return points, conform.Conform.from_field(self.field(shift), *camera(), points, plane=0.3, ramp=0.1)

    def test_a_point_seen_where_the_field_is_nonzero_moves_by_it(self):
        points, field = self.build(np.array([16.0, 0.0]))
        moved = field.apply(points)
        rotation, scale, centre, size = camera()
        before = conform.project(points, rotation, scale, centre, size)
        after = conform.project(moved, rotation, scale, centre, size)
        near = (
            (points[:, 2] > 0.3)
            & (points[:, 1] > 0.65)
            & (np.abs(before[:, 0] - 420) < 60)
            & (np.abs(before[:, 1] - 420) < 60)
        )
        assert near.sum() > 20
        assert np.median(after[near, 0] - before[near, 0]) == pytest.approx(16.0, abs=2.0)

    def test_a_point_outside_the_window_stays(self):
        points, field = self.build(np.array([16.0, 0.0]))
        moved = field.apply(points)
        rotation, scale, centre, size = camera()
        before = conform.project(points, rotation, scale, centre, size)
        outside = (points[:, 2] > 0.1) & (before[:, 0] < 270)
        assert np.abs(moved[outside] - points[outside]).max() < 1e-3

    def test_the_far_side_of_the_head_stays(self):
        points, field = self.build(np.array([16.0, 0.0]))
        moved = field.apply(points)
        behind = points[:, 2] < -0.1
        assert np.abs(moved[behind] - points[behind]).max() < 1e-9
