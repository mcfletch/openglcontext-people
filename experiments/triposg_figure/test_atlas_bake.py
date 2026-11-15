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


class TestFlanks:
    """A sphere whose top is red and bottom blue (labels 1 and 2); the front and back cameras see everything but the sides."""

    def setup_scene(self, viewer, side_colours, views=('front', 'back', 'side')):
        positions, faces = ball()
        centre = positions[faces].mean(axis=1)
        face_labels = np.where(centre[:, 1] > 0, 1, 2).astype(np.uint8)
        new_positions, new_faces, uv = bake.unwrap(positions, faces, face_labels, resolution=128)
        rows = np.arange(SIZE)[:, None] * np.ones((1, SIZE))
        picture = np.where((rows < SIZE / 2)[..., None], np.array([220, 30, 30]), np.array([30, 30, 220])).astype(np.uint8)
        side = np.where((rows < SIZE / 2)[..., None], np.array(side_colours[0]), np.array(side_colours[1])).astype(np.uint8)
        everything = {'front': picture, 'back': picture, 'side': side, 'side2': side[:, ::-1]}
        photos = {view: everything[view] for view in views}
        mask = disc()
        cameras = {}
        for name in photos:
            cameras[name] = labels.fit_front_camera(positions @ bake.ROTATIONS[name].T, faces, mask, viewer)
        masks = dict.fromkeys(photos, mask)
        stats = {}
        texture = bake.bake(
            new_positions, new_faces, uv, photos, cameras, viewer, 128, masks=masks, face_labels=face_labels, stats=stats
        )
        return new_positions, new_faces, uv, face_labels, texture, stats

    def flank_colours(self, scene, label, sign=0):
        new_positions, new_faces, uv, face_labels, texture, _ = scene
        centre = new_positions[new_faces].mean(axis=1)
        side = np.abs(centre[:, 0]) > 0.5 if sign == 0 else centre[:, 0] * sign > 0.5
        pick = side & (face_labels == label)
        pixel = (uv[new_faces].mean(axis=1) * 127).astype(int)[pick]
        return texture[pixel[:, 1], pixel[:, 0]].astype(int)

    def test_the_side_view_paints_a_flank_when_it_agrees_with_the_front_and_back(self, viewer):
        scene = self.setup_scene(viewer, ((220, 30, 30), (30, 30, 220)))
        assert scene[5]['side'] > 0
        top = self.flank_colours(scene, 1)
        assert len(top) > 20 and (top[:, 0] > top[:, 2]).mean() > 0.95

    def test_the_side_view_is_not_used_where_its_colour_is_not_the_labels(self, viewer):
        scene = self.setup_scene(viewer, ((30, 200, 30), (30, 200, 30)))  # a green no front or back pixel shows
        assert scene[5]['side'] == 0
        top = self.flank_colours(scene, 1)
        bottom = self.flank_colours(scene, 2)
        assert (top[:, 0] > top[:, 2]).mean() > 0.95  # filled from the red of the same label, not the blue below it
        assert (bottom[:, 2] > bottom[:, 0]).mean() > 0.95

    def test_the_mirrored_side_view_paints_the_flank_the_side_picture_cannot_see(self, viewer):
        one = self.setup_scene(viewer, ((220, 30, 30), (30, 30, 220)), views=('front', 'back', 'side'))
        both = self.setup_scene(viewer, ((220, 30, 30), (30, 30, 220)), views=('front', 'back', 'side', 'side2'))
        assert both[5]['side'] > 1.5 * one[5]['side']
        assert both[5]['filled'] < one[5]['filled']
        far = self.flank_colours(both, 1, sign=1)
        assert len(far) > 10 and (far[:, 0] > far[:, 2]).mean() > 0.95

    def test_a_darker_side_picture_is_matched_to_the_front_where_they_overlap(self, viewer):
        scene = self.setup_scene(viewer, ((170, 20, 20), (20, 20, 170)))  # the same colours, an exposure lower
        assert scene[5]['side'] > 0  # accepted once matched; unmatched it is far outside the label's palette
        top = self.flank_colours(scene, 1)
        assert len(top) > 20 and abs(np.median(top[:, 0]) - 220) < 20


class TestFaceViews:
    def test_a_face_view_takes_over_inside_the_head_region_only(self, viewer):
        positions, faces = ball()
        face_labels = np.ones(len(faces), np.uint8)
        new_positions, new_faces, uv = bake.unwrap(positions, faces, face_labels, resolution=128)
        red = np.zeros((SIZE, SIZE, 3), np.uint8)
        red[:] = (220, 30, 30)
        green = red.copy()
        green[:] = (30, 200, 30)
        mask = disc()
        cameras = {name: labels.fit_front_camera(positions @ bake.ROTATIONS[name].T, faces, mask, viewer) for name in ('front', 'back')}
        cameras['face_front'] = cameras['front']
        rotations = {**bake.ROTATIONS, 'face_front': np.eye(3)}
        photos = {'front': red, 'back': red, 'face_front': green}
        masks = dict.fromkeys(photos, mask)
        texture = bake.bake(
            new_positions, new_faces, uv, photos, cameras, viewer, 128, masks=masks, face_labels=face_labels,
            rotations=rotations, head=(np.array([0.0, 0.3, 0.52]), 0.25),
        )  # fmt: skip
        centre = new_positions[new_faces].mean(axis=1)
        pixel = (uv[new_faces].mean(axis=1) * 127).astype(int)
        colours = texture[pixel[:, 1], pixel[:, 0]].astype(int)
        inside = (centre[:, 2] > 0.4) & (np.linalg.norm(centre - [0.0, 0.3, 0.52], axis=1) < 0.2)
        outside = (centre[:, 2] > 0.4) & (np.linalg.norm(centre - [0.0, 0.3, 0.52], axis=1) > 0.45)
        assert inside.sum() > 5 and outside.sum() > 20
        assert (colours[inside, 1] > colours[inside, 0]).mean() > 0.9  # green, the face view
        assert (colours[outside, 0] > colours[outside, 1]).mean() > 0.95  # red, the front photograph

    def test_a_face_view_does_not_paint_what_is_not_the_head(self, viewer):
        positions, faces = ball()
        centre_of_face = positions[faces].mean(axis=1)
        face_labels = np.where(centre_of_face[:, 1] > 0.15, 11, 4).astype(np.uint8)  # a head above, clothes below
        new_positions, new_faces, uv = bake.unwrap(positions, faces, face_labels, resolution=128)
        red = np.zeros((SIZE, SIZE, 3), np.uint8)
        red[:] = (220, 30, 30)
        green = red.copy()
        green[:] = (30, 200, 30)
        mask = disc()
        cameras = {name: labels.fit_front_camera(positions @ bake.ROTATIONS[name].T, faces, mask, viewer) for name in ('front', 'back')}
        cameras['face_front'] = cameras['front']
        photos = {'front': red, 'back': red, 'face_front': green}
        texture = bake.bake(
            new_positions, new_faces, uv, photos, cameras, viewer, 128, masks=dict.fromkeys(photos, mask), face_labels=face_labels,
            rotations={**bake.ROTATIONS, 'face_front': np.eye(3)}, head=(np.array([0.0, 0.2, 0.52]), 0.6),
        )  # fmt: skip
        centre = new_positions[new_faces].mean(axis=1)
        pixel = (uv[new_faces].mean(axis=1) * 127).astype(int)
        colours = texture[pixel[:, 1], pixel[:, 0]].astype(int)
        head = (centre[:, 2] > 0.4) & (face_labels == 11) & (centre[:, 1] > 0.3)
        clothes = (centre[:, 2] > 0.4) & (face_labels == 4) & (centre[:, 1] < 0.0)
        assert head.sum() > 5 and clothes.sum() > 5
        assert (colours[head, 1] > colours[head, 0]).mean() > 0.9
        assert (colours[clothes, 0] > colours[clothes, 1]).mean() > 0.95  # inside the head's sphere, but clothes
