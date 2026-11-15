"""Registering a picture's edges to a mesh render's edges, on synthetic images with a known displacement."""

import edge_register
import numpy as np
import pytest
from scipy import ndimage

SIZE = 320


def scene(seed=5):
    """Soft blobs and a ring: structure at several scales, the way a head's ear, eye and hairline are."""
    rng = np.random.default_rng(seed)
    image = np.zeros((SIZE, SIZE))
    rows, columns = np.mgrid[:SIZE, :SIZE]
    for _ in range(40):
        y, x, radius = rng.uniform(40, SIZE - 40), rng.uniform(40, SIZE - 40), rng.uniform(5, 18)
        image += rng.uniform(0.3, 1.0) * np.exp(-((rows - y) ** 2 + (columns - x) ** 2) / (2 * radius**2))
    ring = np.hypot(rows - rng.uniform(100, 220), columns - rng.uniform(100, 220))
    image += 0.8 * np.exp(-((ring - 40) ** 2) / 18)
    return image


def shifted(image, shift):
    """``image`` moved by ``shift`` (column, row) pixels: the result at q is the image at q - shift."""
    return ndimage.shift(image, (shift[1], shift[0]), order=1, mode='nearest')


class TestRegister:
    def test_a_uniform_shift_is_found(self):
        reference = scene()
        moving = shifted(reference, (28.0, -12.0))
        field = edge_register.register(
            edge_register.edge_map(reference), edge_register.edge_map(moving), np.ones((SIZE, SIZE), bool)
        )
        middle = field[100:220, 100:220].reshape(-1, 2)
        assert np.median(middle[:, 0]) == pytest.approx(28.0, abs=2.0)
        assert np.median(middle[:, 1]) == pytest.approx(-12.0, abs=2.0)

    def test_the_warped_picture_agrees_with_the_reference_better(self):
        reference = scene()
        moving = shifted(reference, (28.0, -12.0))
        region = np.zeros((SIZE, SIZE), bool)
        region[60:-60, 60:-60] = True  # the border of a shifted picture is not the picture's
        ref_edges, mov_edges = edge_register.edge_map(reference), edge_register.edge_map(moving)
        before = edge_register.agreement(ref_edges, mov_edges, region)
        field = edge_register.register(ref_edges, mov_edges, region)
        after = edge_register.agreement(
            ref_edges, edge_register.edge_map(edge_register.warp(moving, field)), region
        )
        assert before < 0.3 and after > 0.85

    def test_where_the_pictures_agree_nothing_moves(self):
        reference = scene()
        field = edge_register.register(
            edge_register.edge_map(reference), edge_register.edge_map(reference), np.ones((SIZE, SIZE), bool)
        )
        assert np.abs(field).max() < 1.0

    def test_a_region_with_no_edges_is_not_moved(self):
        reference = scene()
        reference[:, SIZE // 2 :] = 0.0  # nothing to match in the right half
        moving = shifted(reference, (20.0, 0.0))
        field = edge_register.register(
            edge_register.edge_map(reference), edge_register.edge_map(moving), np.ones((SIZE, SIZE), bool)
        )
        assert np.abs(field[:, SIZE - 40 :]).max() < 5.0

    def test_the_field_does_not_fold(self):
        reference = scene()
        moving = shifted(reference, (28.0, -12.0))
        field = edge_register.register(
            edge_register.edge_map(reference), edge_register.edge_map(moving), np.ones((SIZE, SIZE), bool)
        )
        d_column = np.gradient(field, axis=1)
        d_row = np.gradient(field, axis=0)
        area = (1.0 + d_column[..., 0]) * (1.0 + d_row[..., 1]) - d_column[..., 1] * d_row[..., 0]
        assert area.min() > 0.3

    def test_the_agreement_of_unrelated_edges_is_low(self):
        region = np.ones((SIZE, SIZE), bool)
        assert (
            edge_register.agreement(
                edge_register.edge_map(scene(1)), edge_register.edge_map(scene(2)), region
            )
            < 0.3
        )


class TestOutside:
    SQUARE = np.array([[60.0, 60.0], [140.0, 60.0], [140.0, 140.0], [60.0, 140.0]])

    def test_the_inside_of_a_polygon_has_no_weight_and_the_far_outside_all_of_it(self):
        weight = edge_register.outside(self.SQUARE, (200, 200))
        assert weight[100, 100] == 0.0
        assert weight[5, 5] > 0.95

    def test_the_weight_grows_with_the_distance_from_the_polygon(self):
        weight = edge_register.outside(self.SQUARE, (200, 200), grow=4, feather=6.0)
        along = weight[100, 140:200]
        assert np.all(np.diff(along) >= -1e-9) and along[0] < 0.2 and along[-1] > 0.9

    def test_the_polygon_is_grown_before_the_feather(self):
        small = edge_register.outside(self.SQUARE, (200, 200), grow=0, feather=2.0)
        grown = edge_register.outside(self.SQUARE, (200, 200), grow=12, feather=2.0)
        assert small[100, 150] > 0.9 and grown[100, 150] < 0.1
