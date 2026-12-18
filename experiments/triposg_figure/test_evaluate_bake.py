"""Measuring how closely a baked atlas reproduces the photographs it was baked from."""

import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'clothes_reduce'))
glview = pytest.importorskip('glview', reason='needs an EGL context')
pytest.importorskip('xatlas')

import atlas_bake as bake  # noqa: E402 the path above is needed first
import evaluate_bake  # noqa: E402 the path above is needed first
import labels  # noqa: E402 the path above is needed first

SIZE = 256


@pytest.fixture(scope='module')
def viewer():
    return glview.Viewer(SIZE)


def scene(viewer, photo_colour, atlas_colour):
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.6)
    positions, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    new_positions, new_faces, uv = bake.unwrap(
        positions, faces, np.ones(len(faces), np.uint8), resolution=128
    )
    rows, columns = np.mgrid[:SIZE, :SIZE]
    mask = (columns - SIZE / 2) ** 2 + (rows - SIZE / 2) ** 2 <= 60**2
    camera = labels.fit_front_camera(positions, faces, mask, viewer)
    photo = np.zeros((SIZE, SIZE, 3), np.uint8)
    photo[:] = photo_colour
    atlas = np.zeros((128, 128, 3), np.uint8)
    atlas[:] = atlas_colour
    return new_positions, new_faces, uv, atlas, photo, mask, camera


class TestEvaluate:
    def test_an_atlas_of_the_photographs_colour_scores_zero(self, viewer):
        positions, faces, uv, atlas, photo, mask, camera = scene(viewer, (200, 40, 40), (200, 40, 40))
        score = evaluate_bake.compare(positions, faces, uv, atlas, photo, mask, camera, viewer)
        assert score['pixels'] > 5000
        assert score['mean'] < 1.5
        assert score['bad'] < 0.01

    def test_a_different_atlas_scores_its_colour_difference(self, viewer):
        positions, faces, uv, atlas, photo, mask, camera = scene(viewer, (200, 40, 40), (40, 40, 200))
        score = evaluate_bake.compare(positions, faces, uv, atlas, photo, mask, camera, viewer)
        assert score['mean'] > 60
        assert score['bad'] > 0.95
