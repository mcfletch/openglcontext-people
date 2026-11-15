"""Unwrapping a labelled mesh and baking photographs into its atlas, on a sphere with a known answer."""

import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'clothes_reduce'))
glview = pytest.importorskip('glview', reason='needs an EGL context')
pytest.importorskip('xatlas')

import atlas_bake as bake  # noqa: E402 the path above is needed first
import labels  # noqa: E402 the path above is needed first

SIZE = 256


@pytest.fixture(scope='module')
def viewer():
    return glview.Viewer(SIZE)


def ball():
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.6)
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def disc(radius=60):
    rows, columns = np.mgrid[:SIZE, :SIZE]
    return (columns - SIZE / 2) ** 2 + (rows - SIZE / 2) ** 2 <= radius**2


class TestUnwrap:
    def test_a_chart_never_spans_two_labels(self):
        positions, faces = ball()
        centre = positions[faces].mean(axis=1)
        face_labels = np.where(centre[:, 1] > 0, 1, 2).astype(np.uint8)
        new_positions, new_faces, uv = bake.unwrap(positions, faces, face_labels, resolution=256)
        top = np.unique(new_faces[face_labels == 1])
        bottom = np.unique(new_faces[face_labels == 2])
        assert len(np.intersect1d(top, bottom)) == 0

    def test_every_face_keeps_its_place_and_gets_area_in_the_atlas(self):
        positions, faces = ball()
        face_labels = np.ones(len(faces), np.uint8)
        new_positions, new_faces, uv = bake.unwrap(positions, faces, face_labels, resolution=256)
        assert len(new_faces) == len(faces)
        assert uv.min() >= 0.0 and uv.max() <= 1.0
        corners = uv[new_faces]
        twice = np.abs(
            (corners[:, 1, 0] - corners[:, 0, 0]) * (corners[:, 2, 1] - corners[:, 0, 1])
            - (corners[:, 2, 0] - corners[:, 0, 0]) * (corners[:, 1, 1] - corners[:, 0, 1])
        )
        assert (twice > 0).all()
        assert np.allclose(new_positions[new_faces], positions[faces])


class TestRaster:
    def test_a_triangle_covers_the_texels_inside_it(self):
        uv = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]])
        found, weights = bake.rasterise(uv, np.array([[0, 1, 2]]), 64)
        inside = found >= 0
        assert inside[10, 10] and not inside[60, 60]  # the corner of the triangle, and a point beyond its hypotenuse
        assert np.allclose(weights[inside].sum(axis=1), 1.0)
        assert abs(inside.sum() - 0.5 * 0.8 * 0.8 * 64 * 64) < 0.04 * 64 * 64


class TestBake:
    def test_front_and_back_photographs_colour_their_own_sides(self, viewer):
        positions, faces = ball()
        face_labels = np.ones(len(faces), np.uint8)
        new_positions, new_faces, uv = bake.unwrap(positions, faces, face_labels, resolution=128)
        front = np.zeros((SIZE, SIZE, 3), np.uint8)
        front[:] = (220, 30, 30)
        back = np.zeros((SIZE, SIZE, 3), np.uint8)
        back[:] = (30, 30, 220)
        cameras = {
            'front': labels.fit_front_camera(positions, faces, disc(), viewer),
            'back': labels.fit_front_camera(positions * (-1, 1, -1), faces, disc(), viewer),
        }
        texture = bake.bake(new_positions, new_faces, uv, {'front': front, 'back': back}, cameras, viewer, 128)
        corners = uv[new_faces]
        centre = new_positions[new_faces].mean(axis=1)
        pixel = (corners.mean(axis=1) * 127).astype(int)
        colours = texture[pixel[:, 1], pixel[:, 0]].astype(int)
        near_front = centre[:, 2] > 0.35
        near_back = centre[:, 2] < -0.35
        assert near_front.sum() > 30 and near_back.sum() > 30
        assert (colours[near_front, 0] > colours[near_front, 2]).mean() > 0.95
        assert (colours[near_back, 2] > colours[near_back, 0]).mean() > 0.95

    def test_a_view_does_not_paint_from_pixels_outside_its_mask_or_surfaces_edge_on(self, viewer):
        positions, faces = ball()
        face_labels = np.ones(len(faces), np.uint8)
        new_positions, new_faces, uv = bake.unwrap(positions, faces, face_labels, resolution=128)
        front = np.zeros((SIZE, SIZE, 3), np.uint8)
        front[:] = (30, 200, 30)  # the sphere's pixels
        front[~disc()] = (200, 200, 200)  # the backdrop, grey, which must never reach the texture of a sphere seen from the front
        mask = disc()
        camera = labels.fit_front_camera(positions, faces, mask, viewer)
        texture = bake.bake(new_positions, new_faces, uv, {'front': front}, {'front': camera}, viewer, 128, masks={'front': mask})
        pixel = (uv[new_faces].mean(axis=1) * 127).astype(int)
        colours = texture[pixel[:, 1], pixel[:, 0]].astype(int)
        assert (np.abs(colours[:, 0] - 200) < 60).mean() < 0.02  # no grey: red channel stays near the green of the sphere, 30
