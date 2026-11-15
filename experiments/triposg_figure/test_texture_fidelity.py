"""Sampling an atlas through a camera, and comparing the result with a picture, on a plane with a known texture."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'clothes_reduce'))
glview = pytest.importorskip('glview', reason='needs an EGL context')

import texture_fidelity  # noqa: E402 the path above is needed first

SIZE = 128


@pytest.fixture(scope='module')
def viewer():
    return glview.Viewer(SIZE)


def square():
    """A unit square in the x-y plane facing +z whose uv is (x, 1 - y): u across, v down, as a picture's."""
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    uv = np.column_stack([positions[:, 0], 1.0 - positions[:, 1]])
    return positions, faces, uv


def gradient(size=64):
    """An atlas whose red grows to the right and whose green grows downward."""
    rows, columns = np.mgrid[:size, :size]
    return np.dstack([columns / (size - 1) * 255.0, rows / (size - 1) * 255.0, np.full((size, size), 40.0)])


def camera():
    """Looking down -z at the unit square: 100 pixels to a unit, the square's middle in the middle of the picture."""
    return np.eye(3), 100.0, np.array([0.5, 0.5]), SIZE


class TestThroughCamera:
    def test_the_atlas_is_read_where_the_surface_lies(self, viewer):
        positions, faces, uv = square()
        image, covered = texture_fidelity.through_camera(viewer, positions, faces, uv, gradient(), *camera())
        assert covered[SIZE // 2, SIZE // 2] and not covered[2, 2]
        left, right = image[SIZE // 2, 40], image[SIZE // 2, 90]
        assert right[0] > left[0] + 60  # red grows to the right
        top, bottom = image[40, SIZE // 2], image[90, SIZE // 2]
        assert bottom[1] > top[1] + 60  # green grows downward

    def test_the_colour_at_a_point_is_the_atlas_there(self, viewer):
        positions, faces, uv = square()
        atlas = gradient()
        image, _ = texture_fidelity.through_camera(viewer, positions, faces, uv, atlas, *camera())
        middle = image[SIZE // 2, SIZE // 2]
        assert middle[0] == pytest.approx(atlas[32, 32, 0], abs=6.0)
        assert middle[1] == pytest.approx(atlas[32, 32, 1], abs=6.0)


class TestFidelity:
    def test_a_picture_compared_with_itself_has_no_difference(self):
        picture = gradient(SIZE).astype(np.uint8)
        region = np.ones((SIZE, SIZE), bool)
        assert texture_fidelity.colour_difference(picture, picture, region) == pytest.approx(0.0, abs=1e-6)

    def test_a_darker_picture_differs_by_its_lightness(self):
        picture = np.full((SIZE, SIZE, 3), 160, np.uint8)
        darker = np.full((SIZE, SIZE, 3), 100, np.uint8)
        assert texture_fidelity.colour_difference(picture, darker, np.ones((SIZE, SIZE), bool)) > 15.0
