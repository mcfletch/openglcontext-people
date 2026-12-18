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


class TestVolume:
    """A bare ball of a head inside a body whose head carries bulk behind it, as a headscarf's drape does."""

    CENTRE = np.array([0.0, 0.6, 0.0])
    RADIUS = 0.4
    HEIGHT = 2.0

    def body_head(self):
        """A ball of radius 0.4, and a second ball of radius 0.3 centred 0.15 behind it, so the body is 0.25 deeper behind."""
        rng = np.random.default_rng(5)
        direction = rng.normal(size=(200000, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        front = 0.4 * direction + self.CENTRE
        rear = 0.3 * direction + self.CENTRE + [0.0, 0.0, -0.15]
        return np.vstack([front, rear])

    def volume(self):
        return conform.Volume.build(self.body_head(), self.CENTRE, self.RADIUS, self.HEIGHT)

    def test_the_back_is_pushed_out_to_the_body(self):
        point = self.CENTRE + [0.0, 0.0, -0.4]
        moved = self.volume().apply(point[None])[0]
        assert moved[2] == pytest.approx(-0.45, abs=0.02)

    def test_a_few_stray_points_beyond_the_surface_do_not_set_the_distance(self):
        spikes = (
            self.CENTRE + np.array([0.0, 0.0, -0.7]) + np.random.default_rng(4).normal(0, 0.005, (12, 3))
        )  # a wisp of hair
        volume = conform.Volume.build(
            np.vstack([self.body_head(), spikes]), self.CENTRE, self.RADIUS, self.HEIGHT
        )
        moved = volume.apply((self.CENTRE + [0.0, 0.0, -0.4])[None])[0]
        assert moved[2] == pytest.approx(-0.45, abs=0.03)

    def test_the_face_does_not_move(self):
        point = self.CENTRE + [0.0, 0.0, 0.4]
        assert np.allclose(self.volume().apply(point[None]), point)

    def test_a_cheek_beside_the_face_does_not_move(self):
        point = self.CENTRE + [0.35, 0.0, -0.03]  # level with the face's middle and far to one side
        assert np.allclose(self.volume().apply(point[None]), point)

    def test_a_point_well_behind_the_face_is_pushed_whatever_its_direction(self):
        point = self.CENTRE + [0.12, 0.0, -0.3]
        moved = self.volume().apply(point[None])[0]
        assert moved[0] > point[0] + 0.01 and moved[2] < point[2] - 0.01

    def test_a_point_below_the_neck_cut_does_not_move(self):
        point = self.CENTRE + [0.0, -0.4, -0.05]
        assert np.allclose(self.volume().apply(point[None]), point, atol=1e-6)

    def test_nothing_moves_inward(self):
        rng = np.random.default_rng(9)
        points = head(2000)
        points += rng.normal(scale=0.02, size=points.shape)
        moved = self.volume().apply(points)
        before = np.linalg.norm(points - self.CENTRE, axis=1)
        after = np.linalg.norm(moved - self.CENTRE, axis=1)
        assert (after >= before - 1e-9).all()

    def test_a_point_moves_no_further_than_the_limit(self):
        point = self.CENTRE + [0.0, 0.0, -0.2]  # far inside the body's rear surface
        moved = self.volume().apply(point[None])[0]
        assert np.linalg.norm(moved - point) <= conform.Volume.LIMIT * self.RADIUS + 1e-9

    def test_a_volume_saved_and_loaded_moves_points_alike(self, tmp_path):
        volume = self.volume()
        volume.save(tmp_path / 'volume.npz')
        points = head(500)
        assert np.allclose(volume.apply(points), conform.Volume.load(tmp_path / 'volume.npz').apply(points))

    def test_apply_all_fills_out_where_a_volume_file_exists(self, tmp_path):
        points = head(500)
        assert np.allclose(conform.apply_all(tmp_path, points), points)
        self.volume().save(tmp_path / conform.VOLUME)
        assert not np.allclose(conform.apply_all(tmp_path, points), points)


class TestRearOutline:
    def test_each_row_gives_the_point_at_its_first_covered_column(self):
        mask = np.zeros((100, 100), bool)
        mask[20:80, 40:70] = True
        mask[30:40, 25:70] = True  # a drape behind the head
        points = conform.rear_outline(mask, scale=100.0, cx=0.0, cy=0.0, low=-1.0, high=1.0, x=0.2)
        assert points.shape == (60, 3)
        assert np.allclose(points[:, 0], 0.2)
        row = np.nonzero(np.isclose(points[:, 1], -(35 + 0.5 - 50) / 100.0))[0][0]
        assert points[row, 2] == pytest.approx((25 + 0.5 - 50) / 100.0)

    def test_only_rows_between_the_heights_are_used(self):
        mask = np.ones((100, 100), bool)
        points = conform.rear_outline(mask, scale=100.0, cx=0.0, cy=0.0, low=-0.1, high=0.2, x=0.0)
        assert points[:, 1].min() > -0.1 and points[:, 1].max() < 0.2 and len(points) == 30

    def test_a_volume_built_with_the_outline_reaches_further_back(self):
        outline = np.column_stack([np.zeros(40), np.linspace(0.45, 0.75, 40), np.full(40, -0.55)])
        plain = TestVolume().volume()
        extended = conform.Volume.build(
            TestVolume().body_head(),
            TestVolume.CENTRE,
            TestVolume.RADIUS,
            TestVolume.HEIGHT,
            outline=outline,
        )
        point = TestVolume.CENTRE + [0.0, 0.0, -0.42]
        assert extended.apply(point[None])[0][2] < plain.apply(point[None])[0][2] - 0.03


class TestWithinSideMask:
    def mask(self):
        mask = np.zeros((100, 100), bool)
        mask[20:80, 40:70] = True
        return mask

    def test_points_inside_the_silhouette_are_kept_and_those_beyond_it_are_not(self):
        # scale 100, picture middle at (z 0, y 0): column c is z = (c + 0.5 - 50) / 100, row r is y = (50 - r - 0.5) / 100
        points = np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, -0.3], [0.0, 0.0, 0.3], [0.0, 0.45, 0.0], [0.0, -0.45, 0.0]]
        )
        inside = conform.within_side_mask(points, self.mask(), 100.0, 0.0, 0.0)
        assert inside.tolist() == [True, False, False, False, False]

    def test_a_margin_admits_points_just_past_the_edge(self):
        point = np.array([[0.0, 0.0, -0.105]])
        assert not conform.within_side_mask(point, self.mask(), 100.0, 0.0, 0.0)[0]
        assert conform.within_side_mask(point, self.mask(), 100.0, 0.0, 0.0, margin=0.02)[0]
