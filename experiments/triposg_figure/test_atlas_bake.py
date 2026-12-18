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

    def test_a_denser_label_gets_more_texels_per_unit_area_and_keeps_its_positions(self):
        positions, faces = ball()
        centre = positions[faces].mean(axis=1)
        face_labels = np.where(centre[:, 1] > 0, 1, 2).astype(np.uint8)

        def share_of_texels_per_area(density):
            """The upper label's atlas area per unit of surface, over the lower label's."""
            new_positions, new_faces, uv = bake.unwrap(
                positions, faces, face_labels, resolution=512, density=density
            )
            assert np.allclose(new_positions[new_faces], positions[faces])
            flat, solid = [], []
            for corners, dimensions in ((uv[new_faces], 2), (new_positions[new_faces], 3)):
                edges = corners[:, 1:] - corners[:, :1]
                if dimensions == 2:
                    flat = np.abs(edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]) / 2
                else:
                    solid = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1) / 2
            ratio = [flat[face_labels == k].sum() / solid[face_labels == k].sum() for k in (1, 2)]
            return ratio[0] / ratio[1]

        assert share_of_texels_per_area(None) == pytest.approx(1.0, rel=0.5)
        assert share_of_texels_per_area({1: 2.0}) > 2.5 * share_of_texels_per_area(None)


class TestRaster:
    def test_a_triangle_covers_the_texels_inside_it(self):
        uv = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]])
        found, weights = bake.rasterise(uv, np.array([[0, 1, 2]]), 64)
        inside = found >= 0
        assert (
            inside[10, 10] and not inside[60, 60]
        )  # the corner of the triangle, and a point beyond its hypotenuse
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
        texture = bake.bake(
            new_positions, new_faces, uv, {'front': front, 'back': back}, cameras, viewer, 128
        )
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
        front[~disc()] = (
            200,
            200,
            200,
        )  # the backdrop, grey, which must never reach the texture of a sphere seen from the front
        mask = disc()
        camera = labels.fit_front_camera(positions, faces, mask, viewer)
        texture = bake.bake(
            new_positions,
            new_faces,
            uv,
            {'front': front},
            {'front': camera},
            viewer,
            128,
            masks={'front': mask},
        )
        pixel = (uv[new_faces].mean(axis=1) * 127).astype(int)
        colours = texture[pixel[:, 1], pixel[:, 0]].astype(int)
        assert (
            np.abs(colours[:, 0] - 200) < 60
        ).mean() < 0.02  # no grey: red channel stays near the green of the sphere, 30


class TestFlanks:
    """A sphere whose top is red and bottom blue (labels 1 and 2); the front and back cameras see everything but the sides."""

    def setup_scene(self, viewer, side_colours, views=('front', 'back', 'side')):
        positions, faces = ball()
        centre = positions[faces].mean(axis=1)
        face_labels = np.where(centre[:, 1] > 0, 1, 2).astype(np.uint8)
        new_positions, new_faces, uv = bake.unwrap(positions, faces, face_labels, resolution=128)
        rows = np.arange(SIZE)[:, None] * np.ones((1, SIZE))
        picture = np.where(
            (rows < SIZE / 2)[..., None], np.array([220, 30, 30]), np.array([30, 30, 220])
        ).astype(np.uint8)
        side = np.where(
            (rows < SIZE / 2)[..., None], np.array(side_colours[0]), np.array(side_colours[1])
        ).astype(np.uint8)
        everything = {'front': picture, 'back': picture, 'side': side, 'side2': side[:, ::-1]}
        photos = {view: everything[view] for view in views}
        mask = disc()
        cameras = {}
        for name in photos:
            cameras[name] = labels.fit_front_camera(positions @ bake.ROTATIONS[name].T, faces, mask, viewer)
        masks = dict.fromkeys(photos, mask)
        stats = {}
        texture = bake.bake(
            new_positions,
            new_faces,
            uv,
            photos,
            cameras,
            viewer,
            128,
            masks=masks,
            face_labels=face_labels,
            stats=stats,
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
        scene = self.setup_scene(
            viewer, ((30, 200, 30), (30, 200, 30))
        )  # a green no front or back pixel shows
        assert scene[5]['side'] == 0
        top = self.flank_colours(scene, 1)
        bottom = self.flank_colours(scene, 2)
        assert (
            top[:, 0] > top[:, 2]
        ).mean() > 0.95  # filled from the red of the same label, not the blue below it
        assert (bottom[:, 2] > bottom[:, 0]).mean() > 0.95

    def test_the_mirrored_side_view_paints_the_flank_the_side_picture_cannot_see(self, viewer):
        one = self.setup_scene(viewer, ((220, 30, 30), (30, 30, 220)), views=('front', 'back', 'side'))
        both = self.setup_scene(
            viewer, ((220, 30, 30), (30, 30, 220)), views=('front', 'back', 'side', 'side2')
        )
        assert both[5]['side'] > 1.5 * one[5]['side']
        assert both[5]['filled'] < one[5]['filled']
        far = self.flank_colours(both, 1, sign=1)
        assert len(far) > 10 and (far[:, 0] > far[:, 2]).mean() > 0.95

    def test_a_darker_side_picture_is_matched_to_the_front_where_they_overlap(self, viewer):
        scene = self.setup_scene(
            viewer, ((170, 20, 20), (20, 20, 170))
        )  # the same colours, an exposure lower
        assert scene[5]['side'] > 0  # accepted once matched; unmatched it is far outside the label's palette
        top = self.flank_colours(scene, 1)
        assert len(top) > 20 and abs(np.median(top[:, 0]) - 220) < 20


class TestFaceViews:
    """The source map says which texels a face view painted (code 4)."""

    def scene(self, viewer, face_labels_of, face_colour, head, rotation_name='face_front', **options):
        positions, faces = ball()
        centre = positions[faces].mean(axis=1)
        face_labels = face_labels_of(centre)
        new_positions, new_faces, uv = bake.unwrap(positions, faces, face_labels, resolution=128)
        primary = np.zeros((SIZE, SIZE, 3), np.uint8)
        primary[:] = (220, 30, 30)
        face = primary.copy()
        face[:] = face_colour
        mask = disc()
        cameras = {
            name: labels.fit_front_camera(positions @ bake.ROTATIONS[name].T, faces, mask, viewer)
            for name in ('front', 'back')
        }
        cameras[rotation_name] = cameras['front']
        photos = {'front': primary, 'back': primary, rotation_name: face}
        sources = np.zeros((128, 128), np.uint8)
        bake.bake(
            new_positions, new_faces, uv, photos, cameras, viewer, 128, masks=dict.fromkeys(photos, mask), face_labels=face_labels,
            rotations={**bake.ROTATIONS, rotation_name: np.eye(3)}, head=head, sources=sources, **options,
        )  # fmt: skip
        pixel = (uv[new_faces].mean(axis=1) * 127).astype(int)
        return new_positions[new_faces].mean(axis=1), face_labels, sources[pixel[:, 1], pixel[:, 0]]

    def test_a_face_view_takes_over_inside_the_head_region_only(self, viewer):
        centre, _, painted_by = self.scene(
            viewer, lambda c: np.ones(len(c), np.uint8), (220, 30, 30), (np.array([0.0, 0.3, 0.52]), 0.25)
        )
        inside = (centre[:, 2] > 0.4) & (np.linalg.norm(centre - [0.0, 0.3, 0.52], axis=1) < 0.2)
        outside = (centre[:, 2] > 0.4) & (np.linalg.norm(centre - [0.0, 0.3, 0.52], axis=1) > 0.45)
        assert inside.sum() > 5 and outside.sum() > 20
        assert (painted_by[inside] == 4).mean() > 0.9
        assert (painted_by[outside] == 4).sum() == 0

    def test_a_face_view_does_not_paint_what_is_not_the_head(self, viewer):
        centre, face_labels, painted_by = self.scene(
            viewer,
            lambda c: np.where(c[:, 1] > 0.15, 11, 4).astype(np.uint8),
            (220, 30, 30),
            (np.array([0.0, 0.2, 0.52]), 0.6),
        )
        head = (centre[:, 2] > 0.4) & (face_labels == 11) & (centre[:, 1] > 0.3)
        clothes = (centre[:, 2] > 0.4) & (face_labels == 4) & (centre[:, 1] < 0.0)
        assert head.sum() > 5 and clothes.sum() > 5
        assert (painted_by[head] == 4).mean() > 0.9
        assert (painted_by[clothes] == 4).sum() == 0  # inside the head's sphere, but clothes

    def test_a_face_view_colour_outside_the_labels_palette_is_not_painted(self, viewer):
        centre, _, painted_by = self.scene(
            viewer, lambda c: np.full(len(c), 11, np.uint8), (20, 20, 20), (np.array([0.0, 0.0, 0.6]), 0.5)
        )  # a hair strand across a cheek
        front = centre[:, 2] > 0.4
        assert (painted_by[front] == 4).sum() == 0


class TestGraftedHead:
    def test_above_the_neck_is_the_head_whatever_the_label_and_below_it_is_not(self, viewer):
        centre, _, painted_by = TestFaceViews().scene(
            viewer,
            lambda c: np.full(len(c), 4, np.uint8),
            (220, 30, 30),
            (np.array([0.0, 0.3, 0.6]), 2.0),
            aligned=True,
            neck=(0.1, 0.1),
        )  # all clothes labels, the face's core wide enough to hold the sphere: the neck's height says what is head
        above = (centre[:, 2] > 0.3) & (centre[:, 1] > 0.15)
        below = (centre[:, 2] > 0.3) & (centre[:, 1] < -0.05)
        assert above.sum() > 5 and below.sum() > 5
        assert (painted_by[above] == 4).mean() > 0.9
        assert (painted_by[below] == 4).sum() == 0

    def test_clothes_beyond_the_faces_core_are_not_painted_by_the_head_pictures(self, viewer):
        centre, _, painted_by = TestFaceViews().scene(
            viewer,
            lambda c: np.full(len(c), 4, np.uint8),
            (220, 30, 30),
            (np.array([0.0, 0.5, 0.0]), 0.1),
            aligned=True,
            neck=(0.1, 0.1),
        )  # the sphere that counts every label is small and well away from the surface in front
        above = (centre[:, 2] > 0.3) & (centre[:, 1] > 0.15)
        assert above.sum() > 5
        assert (painted_by[above] == 4).sum() == 0

    def test_a_clothes_label_within_seven_tenths_of_the_radius_is_still_the_face(self, viewer):
        centre, _, painted_by = TestFaceViews().scene(
            viewer,
            lambda c: np.full(len(c), 4, np.uint8),
            (220, 30, 30),
            (np.array([0.0, 0.0, 0.0]), 1.0),
            aligned=True,
            neck=(0.1, 0.1),
        )  # a beard the segmenter calls a jacket lies about 0.6 radii from the face's centre
        surface = np.linalg.norm(centre, axis=1)
        above = (centre[:, 2] > 0.3) & (centre[:, 1] > 0.15)
        assert above.sum() > 5 and 0.5 < (surface[above] / 1.0).mean() < 0.7
        assert (painted_by[above] == 4).mean() > 0.9

    def test_a_turned_picture_that_disagrees_with_the_restored_one_loses_to_it(self, viewer):
        positions, faces = ball()
        face_labels = np.full(len(faces), 11, np.uint8)
        new_positions, new_faces, uv = bake.unwrap(positions, faces, face_labels, resolution=128)
        mask = disc()
        cameras = {
            name: labels.fit_front_camera(positions @ bake.ROTATIONS[name].T, faces, mask, viewer)
            for name in ('front', 'back')
        }
        cameras['face_restore'] = cameras['face_turned'] = cameras['front']
        photos = {
            'front': np.full((SIZE, SIZE, 3), (200, 150, 120), np.uint8),
            'back': np.full((SIZE, SIZE, 3), (200, 150, 120), np.uint8),
            'face_restore': np.full((SIZE, SIZE, 3), (200, 150, 120), np.uint8),
            'face_turned': np.full(
                (SIZE, SIZE, 3), (20, 20, 20), np.uint8
            ),  # a strand of hair where the other picture has skin
        }
        texture = bake.bake(
            new_positions, new_faces, uv, photos, cameras, viewer, 128, masks=dict.fromkeys(photos, mask), face_labels=face_labels,
            rotations={**bake.ROTATIONS, 'face_restore': np.eye(3), 'face_turned': np.eye(3)},
            head=(np.array([0.0, 0.0, 0.6]), 0.6), aligned=True,
        )  # fmt: skip
        pixel = (uv[new_faces].mean(axis=1) * 127).astype(int)
        front = new_positions[new_faces].mean(axis=1)[:, 2] > 0.4
        painted = texture[pixel[front, 1], pixel[front, 0]].astype(int)
        assert front.sum() > 20
        assert np.abs(painted - [200, 150, 120]).max(axis=1).mean() < 15


class TestMirroredView:
    def baked(self, viewer, mirrors):
        positions, faces = ball()
        face_labels = np.full(len(faces), 11, np.uint8)
        new_positions, new_faces, uv = bake.unwrap(positions, faces, face_labels, resolution=128)
        mask = disc()
        cameras = {
            name: labels.fit_front_camera(positions @ bake.ROTATIONS[name].T, faces, mask, viewer)
            for name in ('front', 'back')
        }
        cameras['face_side'] = cameras['front']
        grey = np.full((SIZE, SIZE, 3), (128, 128, 128), np.uint8)
        side = grey.copy()
        side[:, : SIZE // 2] = (220, 30, 30)  # the left half of the picture red, the right half blue
        side[:, SIZE // 2 :] = (30, 30, 220)
        photos = {'front': grey, 'back': grey, 'face_side': side}
        texture = bake.bake(
            new_positions, new_faces, uv, photos, cameras, viewer, 128, masks=dict.fromkeys(photos, mask), face_labels=face_labels,
            rotations={**bake.ROTATIONS, 'face_side': np.eye(3)}, head=(np.array([0.0, 0.0, 0.6]), 0.8),
            aligned=True, mirrors=mirrors,
        )  # fmt: skip
        pixel = (uv[new_faces].mean(axis=1) * 127).astype(int)
        centre = new_positions[new_faces].mean(axis=1)
        painted = texture[pixel[:, 1], pixel[:, 0]].astype(int)
        return centre, painted

    def test_a_picture_seen_through_a_mirror_paints_the_other_side_of_the_head(self, viewer):
        centre, painted = self.baked(viewer, {'face_side': 0.0})
        left = (centre[:, 2] > 0.3) & (centre[:, 0] < -0.15)
        right = (centre[:, 2] > 0.3) & (centre[:, 0] > 0.15)
        assert left.sum() > 10 and right.sum() > 10
        assert (
            painted[left, 2].mean() > painted[left, 0].mean() + 20
        )  # the left of the mesh takes the picture's right half, blue
        assert painted[right, 0].mean() > painted[right, 2].mean() + 20

    def test_the_same_picture_without_a_mirror_paints_where_it_is(self, viewer):
        centre, painted = self.baked(viewer, None)
        left = (centre[:, 2] > 0.3) & (centre[:, 0] < -0.15)
        assert painted[left, 0].mean() > painted[left, 2].mean() + 20


class TestDelightSurface:
    def scene(self):
        rng = np.random.default_rng(4)
        points = rng.uniform(-0.5, 0.5, size=(6000, 3))
        points[:, 2] = 0.0  # a flat sheet
        colours = np.full((6000, 3), (200.0, 160.0, 120.0))
        return points, colours

    def test_a_narrow_dark_crease_is_lifted_and_a_wide_dark_area_is_not(self):
        points, colours = self.scene()
        crease = np.abs(points[:, 0]) < 0.015
        wide = points[:, 1] > 0.3
        colours[crease] = (110, 85, 65)
        colours[wide & ~crease] = (110, 85, 65)
        groups = np.full(len(points), 4)
        out = bake.delight_surface(points, groups, colours)
        assert (
            out[crease & (points[:, 1] < 0.0)].sum(axis=1).mean()
            > colours[crease & (points[:, 1] < 0.0)].sum(axis=1).mean() + 30
        )
        inside_wide = wide & (points[:, 1] > 0.42) & ~crease
        assert np.abs(out[inside_wide] - colours[inside_wide]).max() < 12

    def test_a_dark_stripe_of_another_hue_is_not_lifted(self):
        points, colours = self.scene()
        stripe = np.abs(points[:, 0]) < 0.015
        colours[stripe] = (40, 60, 150)  # a blue stripe on a tan cloth
        out = bake.delight_surface(points, np.full(len(points), 4), colours)
        assert np.abs(out[stripe] - colours[stripe]).max() < 8

    def test_other_labels_are_untouched(self):
        points, colours = self.scene()
        colours[np.abs(points[:, 0]) < 0.015] = (110, 85, 65)
        groups = np.full(len(points), 2)  # hair
        out = bake.delight_surface(points, groups, colours)
        assert np.array_equal(out, colours)

    def test_an_even_surface_is_left_alone(self):
        points, colours = self.scene()
        out = bake.delight_surface(points, np.full(len(points), 4), colours)
        assert np.abs(out - colours).max() < 1.5

    def test_the_lift_is_limited(self):
        points, colours = self.scene()
        colours[np.abs(points[:, 0]) < 0.015] = (10, 10, 10)
        out = bake.delight_surface(points, np.full(len(points), 4), colours, limit=6.0)
        dark = np.abs(points[:, 0]) < 0.015
        assert (bake._lab(out[dark])[:, 0] - bake._lab(colours[dark])[:, 0]).max() < 6.5


class TestNormalAtlas:
    def sheet(self):
        """Two triangles over the unit square in x, y with uv = (x, y) in the atlas's [0, 1]: u along x, v along y."""
        positions = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        return positions, faces, positions[:, :2].copy()

    def detail(self, normal):
        rng = np.random.default_rng(6)
        points = np.column_stack([rng.uniform(0, 1, 4000), rng.uniform(0, 1, 4000), np.zeros(4000)])
        return points, np.tile(np.asarray(normal, float) / np.linalg.norm(normal), (4000, 1))

    def centre(self, atlas):
        return atlas[48, 16].astype(int)

    def test_a_flat_detail_surface_is_the_blue_of_no_change(self):
        positions, faces, uv = self.sheet()
        atlas = bake.normal_atlas(positions, faces, uv, *self.detail([0, 0, 1]), 64)
        assert atlas.shape == (64, 64, 3) and atlas.dtype == np.uint8
        assert np.abs(atlas[10:54, 10:54].astype(int) - [128, 128, 255]).max() <= 1

    def test_a_detail_normal_leaning_along_u_moves_red(self):
        positions, faces, uv = self.sheet()
        atlas = bake.normal_atlas(positions, faces, uv, *self.detail([0.5, 0, 1]), 64)
        pixel = atlas[32, 32].astype(int)
        assert (
            pixel[0] > 150 and abs(pixel[1] - 128) <= 1
        )  # x = 0.447 of unit length: (0.447 * 0.5 + 0.5) * 255 = 184

    def test_a_detail_normal_leaning_along_v_moves_green_up_not_down(self):
        positions, faces, uv = self.sheet()
        atlas = bake.normal_atlas(positions, faces, uv, *self.detail([0, 0.5, 1]), 64)
        pixel = atlas[32, 32].astype(int)
        assert (
            pixel[1] > 150 and abs(pixel[0] - 128) <= 1
        )  # v is up in the atlas, and the picture's rows run down: the caller flips the image with the uv

    def test_a_detail_normal_pointing_into_the_mesh_is_replaced_by_the_mesh_normal(self):
        positions, faces, uv = self.sheet()
        atlas = bake.normal_atlas(positions, faces, uv, *self.detail([0, 0, -1]), 64)
        assert np.abs(atlas[10:54, 10:54].astype(int) - [128, 128, 255]).max() <= 1

    def test_a_detail_normal_leaning_past_the_tilt_limit_is_brought_to_it(self):
        positions, faces, uv = self.sheet()
        atlas = bake.normal_atlas(positions, faces, uv, *self.detail([5, 0, 1]), 64, tilt=30.0)
        x = atlas[32, 32, 0] / 255 * 2 - 1
        assert x == pytest.approx(np.sin(np.radians(30)), abs=0.02)
        assert atlas[32, 32, 2] / 255 * 2 - 1 == pytest.approx(np.cos(np.radians(30)), abs=0.02)

    def test_the_margin_round_the_charts_is_filled(self):
        positions, faces, uv = self.sheet()
        positions, uv = positions * 0.5, uv * 0.5  # the sheet covers a quarter of the atlas
        atlas = bake.normal_atlas(positions, faces, uv, *self.detail([0.5, 0, 1]), 64)
        assert atlas[33, 33, 0] > 150  # within the gutter, with the chart's value
        assert np.abs(atlas[60, 60].astype(int) - [128, 128, 255]).max() <= 1  # beyond it, flat


class TestNormalMapInTheEnginesFrame:
    """A normal map is decoded by a renderer in a frame of its own making: the vertex tangents it estimates, interpolated across each triangle."""

    def decoded(self, size=128, tilt=89.0):
        estimate = pytest.importorskip('OpenGLContext.loaders.gltf.meshes').estimate_tangents
        # a dome of 8 by 8 quads laid out in one chart: its triangles are large and curve away from one another
        axis = np.linspace(-0.5, 0.5, 9)
        grid_x, grid_y = (grid.ravel() for grid in np.meshgrid(axis, axis))
        new_positions = np.column_stack([grid_x, grid_y, np.sqrt(0.8**2 - grid_x**2 - grid_y**2)])
        corner = np.arange(81).reshape(9, 9)
        lower, upper = corner[:-1, :-1].ravel(), corner[1:, 1:].ravel()
        new_faces = np.vstack(
            [np.column_stack([lower, lower + 1, upper]), np.column_stack([lower, upper, upper - 1])]
        )
        uv = (new_positions[:, :2] + 0.5) * 0.8 + 0.1
        rng = np.random.default_rng(4)
        direction = rng.normal(size=(60000, 3))
        direction[:, 2] = np.abs(direction[:, 2])
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        lean = np.array(
            [0.6, 0.3, 0.0]
        )  # the detail leans well away from the surface: a wrong frame turns that lean the wrong way
        leaning = direction + lean
        leaning /= np.linalg.norm(leaning, axis=1, keepdims=True)
        atlas = bake.normal_atlas(new_positions, new_faces, uv, direction * 0.8, leaning, size, tilt=tilt)
        normals = bake.smooth_normals(new_positions, new_faces)
        gltf_uv = np.stack([uv[:, 0], 1.0 - uv[:, 1]], axis=1)
        tangents = estimate(new_positions, normals, gltf_uv, new_faces.astype(np.uint32).reshape(-1))
        found, bary = bake.rasterise(uv, new_faces, size)
        covered = found >= 0
        corners = new_faces[found[covered]]
        weights = bary[covered]
        normal = np.einsum('nk,nkc->nc', weights, normals[corners])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        tangent = np.einsum('nk,nkc->nc', weights, tangents[corners][:, :, :3])
        tangent -= normal * np.einsum('ij,ij->i', tangent, normal)[:, None]
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        handed = tangents[corners[np.arange(len(corners)), np.argmax(weights, axis=1)], 3]
        bitangent = np.cross(normal, tangent) * handed[:, None]
        local = atlas[covered] / 255.0 * 2.0 - 1.0
        wanted = np.einsum('nk,nkc->nc', weights, new_positions[corners])
        wanted /= np.linalg.norm(wanted, axis=1, keepdims=True)
        wanted += lean
        wanted /= np.linalg.norm(wanted, axis=1, keepdims=True)
        seen = local[:, :1] * tangent + local[:, 1:2] * bitangent + local[:, 2:] * normal
        seen /= np.linalg.norm(seen, axis=1, keepdims=True)  # a shader normalises what it samples
        return np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i', seen, wanted), -1.0, 1.0)))

    def test_a_coarse_dome_reads_back_as_the_sphere_through_the_engines_tangents(self):
        error = self.decoded()
        assert np.percentile(error, 99) < 1.5


class TestSurfaceMaps:
    def test_each_label_gets_its_roughness_in_the_green_channel_and_no_metal(self):
        positions, faces = ball()
        centre = positions[faces].mean(axis=1)
        face_labels = np.where(centre[:, 1] > 0, 11, 4).astype(np.uint8)  # a face above, a shirt below
        new_positions, new_faces, uv = bake.unwrap(positions, faces, face_labels, resolution=128)
        maps = bake.roughness_atlas(new_faces, uv, face_labels, 128)
        assert maps.shape == (128, 128, 3) and maps.dtype == np.uint8
        pixel = (uv[new_faces].mean(axis=1) * 127).astype(int)
        values = maps[pixel[:, 1], pixel[:, 0]]
        top, bottom = face_labels == 11, face_labels == 4
        assert abs(values[top, 1].mean() / 255 - bake.ROUGHNESS[11]) < 0.04
        assert abs(values[bottom, 1].mean() / 255 - bake.ROUGHNESS[4]) < 0.04
        assert values[:, 2].max() == 0  # metallic
        assert bake.ROUGHNESS[11] < bake.ROUGHNESS[4]  # skin shines more than cloth

    def test_the_edge_between_two_regions_is_a_gradient_not_a_step(self):
        grid = np.linspace(0.05, 0.95, 19)
        xs, ys = np.meshgrid(grid, grid)
        uv = np.column_stack([xs.ravel(), ys.ravel()])
        index = np.arange(len(uv)).reshape(19, 19)
        quads = np.stack([index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]], axis=-1).reshape(
            -1, 4
        )
        faces = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        centre = uv[faces].mean(axis=1)
        face_labels = np.where(centre[:, 0] < 0.5, 11, 4).astype(np.uint8)
        green = bake.roughness_atlas(faces, uv, face_labels, 128)[..., 1].astype(int)
        row = green[64, 10:118]
        assert (
            abs(int(row[0]) - 255 * bake.ROUGHNESS[11]) < 10
            and abs(int(row[-1]) - 255 * bake.ROUGHNESS[4]) < 10
        )
        assert np.abs(np.diff(row)).max() < 0.2 * 255 * (
            bake.ROUGHNESS[4] - bake.ROUGHNESS[11]
        )  # no neighbouring pair spans a fifth of the difference


class TestNormals:
    def test_smooth_normals_follow_the_sphere_and_agree_across_split_vertices(self):
        positions, faces = ball()
        face_labels = (np.arange(len(faces)) % 2).astype(np.uint8)  # split every vertex between two labels
        new_positions, new_faces, uv = bake.unwrap(positions, faces, face_labels, resolution=128)
        assert len(new_positions) > len(positions)
        normals = bake.smooth_normals(new_positions, new_faces)
        radial = new_positions / np.linalg.norm(new_positions, axis=1, keepdims=True)
        assert (np.einsum('ij,ij->i', normals, radial) > 0.98).all()
        assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)


class TestHeadViewsOnRealisticLabels:
    """SegFormer calls parts of a face an arm or a leg, and a face view must still paint them; and it must not paint what the front shows is skin."""

    def run(self, viewer, face_labels_of, primary_of, face_colour):
        positions, faces = ball()
        centre = positions[faces].mean(axis=1)
        face_labels = face_labels_of(centre)
        new_positions, new_faces, uv = bake.unwrap(positions, faces, face_labels, resolution=128)
        rows = np.arange(SIZE)[:, None] * np.ones((1, SIZE))
        primary = primary_of(rows)
        face = np.zeros((SIZE, SIZE, 3), np.uint8)
        face[:] = face_colour
        mask = disc()
        cameras = {
            name: labels.fit_front_camera(positions @ bake.ROTATIONS[name].T, faces, mask, viewer)
            for name in ('front', 'back')
        }
        cameras['face_front'] = cameras['front']
        photos = {'front': primary, 'back': primary, 'face_front': face}
        sources = np.zeros((128, 128), np.uint8)
        bake.bake(
            new_positions, new_faces, uv, photos, cameras, viewer, 128, masks=dict.fromkeys(photos, mask), face_labels=face_labels,
            rotations={**bake.ROTATIONS, 'face_front': np.eye(3)}, head=(np.array([0.0, 0.0, 0.6]), 0.9), sources=sources,
        )  # fmt: skip
        pixel = (uv[new_faces].mean(axis=1) * 127).astype(int)
        return new_positions[new_faces].mean(axis=1), face_labels, sources[pixel[:, 1], pixel[:, 0]]

    def test_a_part_of_the_face_labelled_an_arm_is_still_painted_by_the_head_views(self, viewer):
        centre, face_labels, painted_by = self.run(
            viewer,
            lambda c: np.where(c[:, 0] > 0, 14, 11).astype(np.uint8),  # half the face is called a left arm
            lambda rows: np.full((SIZE, SIZE, 3), (220, 30, 30), np.uint8),
            (220, 30, 30),
        )
        front = centre[:, 2] > 0.4
        assert (painted_by[front & (face_labels == 14)] == 4).mean() > 0.9
        assert (painted_by[front & (face_labels == 11)] == 4).mean() > 0.9

    def test_a_head_view_colour_far_from_what_the_front_photograph_shows_there_is_refused(self, viewer):
        def primary_of(rows):
            half = np.where((rows < SIZE / 2)[..., None], np.array([200, 160, 130]), np.array([30, 25, 25]))
            return half.astype(np.uint8)  # skin above, dark hair below, so the label's palette admits both

        centre, _, painted_by = self.run(
            viewer, lambda c: np.full(len(c), 11, np.uint8), primary_of, (30, 25, 25)
        )  # a dark view
        front = centre[:, 2] > 0.4
        upper, lower = front & (centre[:, 1] > 0.15), front & (centre[:, 1] < -0.15)
        assert upper.sum() > 10 and lower.sum() > 10
        assert (painted_by[upper] == 4).sum() == 0  # dark over skin: refused
        assert (painted_by[lower] == 4).mean() > 0.9  # dark over dark: kept


class TestSkinOnFur:
    """Fur a segmenter called skin, on a sheet of neck skin: grey-brown fur beside pink skin."""

    SKIN = np.array([225.0, 170.0, 150.0])
    FUR = np.array([100.0, 90.0, 80.0])

    def sheet(self):
        axis = np.linspace(0.0, 1.0, 40)
        grid_x, grid_y = np.meshgrid(axis, axis)
        points = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.zeros(1600)])
        return points, np.full(1600, 11)

    def test_painted_fur_labelled_skin_takes_the_label_of_the_coat_beside_it(self):
        points, groups = self.sheet()
        colours = np.where((points[:, 0] < 0.5)[:, None], self.SKIN, self.FUR)
        groups = np.where(points[:, 0] < 0.5, 12, 11)  # the fur on the right is labelled skin too
        coat = points[:, 0] > 0.9
        groups = np.where(coat, 4, groups)  # a coat that is labelled as one
        out = bake._reclaim_skin(points, groups, colours, np.ones(1600, bool), np.zeros(1600, bool))
        fur = (points[:, 0] > 0.55) & (points[:, 0] < 0.9)
        assert (out[fur] == 4).all()
        assert (out[points[:, 0] < 0.5] == 12).all()

    def test_an_unpainted_patch_beside_fur_is_not_filled_as_skin(self):
        points, groups = self.sheet()
        painted = ~((points[:, 0] > 0.6) & (points[:, 0] < 0.7))
        colours = np.where((points[:, 0] < 0.5)[:, None], self.SKIN, self.FUR)
        groups = np.where(points[:, 0] < 0.5, 12, np.where(points[:, 0] > 0.9, 4, 11))
        out = bake._reclaim_skin(points, groups, colours, painted, np.zeros(1600, bool))
        gap = (points[:, 0] > 0.6) & (points[:, 0] < 0.7)
        assert (out[gap] == 4).mean() > 0.9

    def test_the_exempt_face_keeps_its_labels_whatever_its_colour(self):
        points, groups = self.sheet()
        colours = np.where((points[:, 0] < 0.5)[:, None], self.SKIN, self.FUR)
        out = bake._reclaim_skin(points, groups, colours, np.ones(1600, bool), np.ones(1600, bool))
        assert (out == 11).all()


class TestEvenSkin:
    def test_shadow_on_a_neck_is_lifted_and_the_hue_kept(self):
        axis = np.linspace(0.0, 1.0, 40)
        grid_x, grid_y = np.meshgrid(axis, axis)
        points = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.zeros(1600)])
        colours = np.tile([225.0, 170.0, 150.0], (1600, 1))
        shadow = points[:, 1] < 0.3
        colours[shadow] *= 0.7
        out = bake._even_skin(points, np.full(1600, 12), colours, 0.0, 1.0)
        assert bake._lab(out[shadow])[:, 0].mean() > bake._lab(colours[shadow])[:, 0].mean() + 5.0
        assert np.abs(out[~shadow] - colours[~shadow]).max() < 1.0

    def test_a_black_beard_in_the_band_is_not_a_shadow_and_is_left_alone(self):
        axis = np.linspace(0.0, 1.0, 40)
        grid_x, grid_y = np.meshgrid(axis, axis)
        points = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.zeros(1600)])
        colours = np.tile([225.0, 170.0, 150.0], (1600, 1))
        beard = points[:, 1] < 0.3
        colours[beard] = [
            70.0,
            35.0,
            25.0,
        ]  # dark brown: its hue is the skin's, its lightness a shadow could not reach
        out = bake._even_skin(points, np.full(1600, 12), colours, 0.0, 1.0)
        assert np.abs(out[beard] - colours[beard]).max() < 1.0

    def test_texels_outside_the_band_or_not_skin_are_left_alone(self):
        axis = np.linspace(0.0, 1.0, 40)
        grid_x, grid_y = np.meshgrid(axis, axis)
        points = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.zeros(1600)])
        colours = np.tile([225.0, 170.0, 150.0], (1600, 1))
        colours[points[:, 1] < 0.3] *= 0.5
        assert np.array_equal(bake._even_skin(points, np.full(1600, 4), colours, 0.0, 1.0), colours)
        assert np.array_equal(bake._even_skin(points, np.full(1600, 12), colours, 2.0, 3.0), colours)


class TestNormalSmoothing:
    def test_noisy_detail_normals_are_averaged_over_their_neighbours(self):
        axis = np.linspace(0.0, 1.0, 5)
        grid_x, grid_y = np.meshgrid(axis, axis)
        positions = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.zeros(25)])
        corner = np.arange(25).reshape(5, 5)
        lower, upper = corner[:-1, :-1].ravel(), corner[1:, 1:].ravel()
        faces = np.vstack(
            [np.column_stack([lower, lower + 1, upper]), np.column_stack([lower, upper, upper - 1])]
        )
        rng = np.random.default_rng(2)
        points = np.column_stack([rng.uniform(0, 1, 20000), rng.uniform(0, 1, 20000), np.zeros(20000)])
        normals = np.column_stack([rng.normal(0, 0.3, 20000), rng.normal(0, 0.3, 20000), np.ones(20000)])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        raw = bake.normal_atlas(positions, faces, positions[:, :2].copy(), points, normals, 64, smoothing=1)[
            8:56, 8:56, :2
        ].astype(float)
        smooth = bake.normal_atlas(
            positions, faces, positions[:, :2].copy(), points, normals, 64, smoothing=16
        )[8:56, 8:56, :2].astype(float)
        assert smooth.std() < 0.5 * raw.std()


class TestNormalStrength:
    def sheet(self):
        positions = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        rng = np.random.default_rng(6)
        points = np.column_stack([rng.uniform(0, 1, 4000), rng.uniform(0, 1, 4000), np.zeros(4000)])
        normals = np.tile(np.array([0.5, 0.0, 1.0]) / np.linalg.norm([0.5, 0.0, 1.0]), (4000, 1))
        return positions, faces, positions[:, :2].copy(), points, normals

    def lean(self, strength):
        positions, faces, uv, points, normals = self.sheet()
        atlas = bake.normal_atlas(
            positions, faces, uv, points, normals, 64, smoothing=1, face_strength=strength
        )
        return atlas[32, 32, 0] / 255 * 2 - 1

    def test_a_face_of_strength_one_is_unchanged(self):
        assert self.lean(np.array([1.0, 1.0])) == pytest.approx(self.lean(None), abs=0.02)

    def test_a_face_of_strength_zero_has_no_lean(self):
        assert self.lean(np.array([0.0, 0.0])) == pytest.approx(0.0, abs=0.02)

    def test_a_face_of_strength_a_half_leans_half_as_far(self):
        assert self.lean(np.array([0.5, 0.5])) == pytest.approx(0.5 * self.lean(None), abs=0.03)


class TestToneMatch:
    def scene(self):
        axis = np.linspace(0.0, 1.0, 60)
        grid_x, grid_y = np.meshgrid(axis, axis)
        points = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.zeros(3600)])
        rng = np.random.default_rng(3)
        base = np.tile([150.0, 110.0, 90.0], (3600, 1))
        reference = base + rng.normal(0.0, 6.0, (3600, 3))  # each picture has fine detail of its own
        gloss = (
            40.0 * points[:, 0][:, None] * np.ones(3)
        )  # the other is glossier toward the right: a smooth brightening
        other_detail = rng.normal(0.0, 6.0, (3600, 3))
        return points, reference, base + gloss + other_detail, gloss

    def test_a_smooth_difference_is_removed_where_both_see_and_carried_a_little_beyond(self):
        points, reference, other, _ = self.scene()
        both = points[:, 0] < 0.6  # the reference sees the left 60 per cent
        out = bake._tone_match(points, other, np.ones(3600, bool), reference, both)
        offset = (out - reference).mean(
            axis=1
        )  # the pictures' own detail averages out over a region; what is left is tone
        assert abs(offset[points[:, 0] < 0.5].mean()) < 1.0
        assert (
            abs(offset[(points[:, 0] > 0.6) & (points[:, 0] < 0.64)].mean()) < 6.0
        )  # just beyond the overlap the correction is carried on
        assert offset[points[:, 0] > 0.8].mean() > 30.0  # far from it, nothing is borrowed

    def test_the_pictures_own_fine_detail_is_kept(self):
        points, reference, other, gloss = self.scene()
        everywhere = np.ones(3600, bool)
        out = bake._tone_match(points, other, everywhere, reference, everywhere)
        assert (
            np.abs(out - (other - gloss)).mean() < 2.5
        )  # the correction is the gloss, and not the other picture's detail

    def test_with_no_overlap_nothing_changes(self):
        points, reference, other, _ = self.scene()
        none = np.zeros(3600, bool)
        assert np.array_equal(bake._tone_match(points, other, np.ones(3600, bool), reference, none), other)


class TestToneMatchMaterials:
    def test_each_material_takes_its_own_correction(self):
        axis = np.linspace(0.0, 1.0, 60)
        grid_x, grid_y = np.meshgrid(axis, axis)
        points = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.zeros(3600)])
        skin = points[:, 0] < 0.5  # skin on the left and hair on the right, touching
        reference = np.where(skin[:, None], [200.0, 150.0, 130.0], [120.0, 60.0, 40.0])
        other = np.where(
            skin[:, None], [225.0, 175.0, 155.0], [100.0, 45.0, 30.0]
        )  # glossier skin, flatter hair
        out = bake._tone_match(points, other, np.ones(3600, bool), reference, np.ones(3600, bool))
        assert np.abs(out[skin] - reference[skin]).mean() < 3.0
        assert np.abs(out[~skin] - reference[~skin]).mean() < 3.0

    def test_a_correction_is_not_borrowed_from_another_material_beyond_the_overlap(self):
        axis = np.linspace(0.0, 1.0, 60)
        grid_x, grid_y = np.meshgrid(axis, axis)
        points = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.zeros(3600)])
        skin = points[:, 0] < 0.5
        reference = np.where(skin[:, None], [200.0, 150.0, 130.0], [120.0, 60.0, 40.0])
        other = np.where(skin[:, None], [225.0, 175.0, 155.0], [120.0, 60.0, 40.0])  # the hair already agrees
        overlap = skin  # only the skin is seen by both
        out = bake._tone_match(points, other, np.ones(3600, bool), reference, overlap)
        assert (
            np.abs(out[~skin] - other[~skin]).max() < 1.0
        )  # the hair keeps its colour: skin's brightening is not carried across


class TestLikeSkin:
    def test_texels_near_the_colour_of_the_face_are_skin_whatever_their_label(self):
        groups = np.array([11, 11, 11, 2, 2, 2, 2])
        colours = np.array(
            [
                [210, 160, 140],
                [200, 150, 130],
                [205, 155, 135],
                [208, 158, 138],
                [110, 50, 30],
                [100, 45, 28],
                [215, 165, 145],
            ],
            float,
        )
        like = bake._like_skin(groups, colours, np.ones(7, bool), minimum=3)
        assert like.tolist() == [
            True,
            True,
            True,
            True,
            False,
            False,
            True,
        ]  # a hair-labelled cheek is skin, and auburn hair is not

    def test_a_head_with_too_little_face_has_none(self):
        groups = np.array([11, 2, 2])
        colours = np.array([[210, 160, 140], [200, 150, 130], [110, 50, 30]], float)
        assert not bake._like_skin(groups, colours, np.ones(3, bool), minimum=5).any()


class TestSkinOnCloth:
    def test_a_garment_texel_is_refused_a_colour_near_the_figures_skin(self):
        groups = np.array([4, 4, 4, 12, 7])
        colours = np.array(
            [
                [225.0, 170.0, 150.0],
                [60.0, 90.0, 140.0],
                [235.0, 235.0, 235.0],
                [225.0, 170.0, 150.0],
                [215.0, 165.0, 145.0],
            ]
        )
        skin = np.array([222.0, 168.0, 148.0])
        keep = bake._cloth_not_skin(groups, colours, skin)
        assert keep.tolist() == [
            False,
            True,
            True,
            True,
            False,
        ]  # skin on a shirt or a dress goes; blue and white stay; skin on skin is skin

    def test_with_no_skin_colour_every_texel_is_kept(self):
        groups = np.array([4, 12])
        assert bake._cloth_not_skin(groups, np.array([[225.0, 170.0, 150.0]] * 2), None).all()


class TestSkinOnClothLighter:
    def test_a_paler_skin_than_the_figures_is_still_skin_and_dark_leather_is_not(self):
        groups = np.array([7, 7, 4, 4])
        skin = np.array([190.0, 130.0, 105.0])  # the figure's skin in the front photograph
        colours = np.array(
            [[235.0, 190.0, 170.0], [80.0, 50.0, 35.0], [40.0, 40.0, 40.0], [210.0, 215.0, 220.0]]
        )  # paler skin, brown leather, black, pale grey
        assert bake._cloth_not_skin(groups, colours, skin).tolist() == [False, True, True, True]


class TestSkinColour:
    def test_the_limbs_give_the_skin_colour_when_there_are_enough_of_them(self):
        groups = np.array([12] * 300 + [11] * 300)
        colours = np.vstack(
            [np.tile([200.0, 150.0, 130.0], (300, 1)), np.tile([230.0, 180.0, 160.0], (300, 1))]
        )
        assert bake._figure_skin(groups, colours, np.ones(600, bool)).tolist() == [200.0, 150.0, 130.0]

    def test_the_face_gives_it_where_sleeves_and_trousers_hide_the_limbs(self):
        groups = np.array([12] * 20 + [11] * 300)
        colours = np.vstack(
            [np.tile([200.0, 150.0, 130.0], (20, 1)), np.tile([230.0, 180.0, 160.0], (300, 1))]
        )
        assert bake._figure_skin(groups, colours, np.ones(320, bool)).tolist() == [230.0, 180.0, 160.0]

    def test_with_neither_there_is_none(self):
        groups = np.array([4] * 400)
        assert bake._figure_skin(groups, np.ones((400, 3)), np.ones(400, bool)) is None


class TestPictureFlag:
    def test_a_point_takes_the_value_of_the_picture_where_the_camera_puts_it(self):
        camera = labels.FrontCamera(
            scale=100.0, cx=0.0, cy=0.0, size=200
        )  # the picture's middle is the origin, 100 pixels to a unit
        picture = np.zeros((200, 200), bool)
        picture[80:120, 150:190] = True  # to the right of the middle, and a little above it
        points = np.array([[0.7, 0.0, 0.3], [-0.7, 0.0, 0.3], [0.0, 0.0, 0.3]])
        assert bake._picture_flag(points, camera, picture).tolist() == [True, False, False]

    def test_a_point_outside_the_picture_is_not_flagged(self):
        camera = labels.FrontCamera(scale=100.0, cx=0.0, cy=0.0, size=200)
        picture = np.ones((200, 200), bool)
        assert not bake._picture_flag(np.array([[5.0, 0.0, 0.0]]), camera, picture).any()


class TestSideOnAlignedHead:
    def baked(self, viewer, label):
        positions, faces = ball()
        face_labels = np.full(len(faces), label, np.uint8)
        new_positions, new_faces, uv = bake.unwrap(positions, faces, face_labels, resolution=128)
        red = np.zeros((SIZE, SIZE, 3), np.uint8)
        red[:] = (220, 30, 30)
        mask = disc()
        photos = {'front': red, 'back': red, 'side': red, 'side2': red[:, ::-1], 'face_front': red}
        cameras = {
            name: labels.fit_front_camera(positions @ bake.ROTATIONS[name].T, faces, mask, viewer)
            for name in ('front', 'back', 'side', 'side2')
        }
        cameras['face_front'] = cameras['front']
        sources = np.zeros((128, 128), np.uint8)
        bake.bake(
            new_positions, new_faces, uv, photos, cameras, viewer, 128, masks=dict.fromkeys(photos, mask), face_labels=face_labels,
            rotations={**bake.ROTATIONS, 'face_front': np.eye(3)}, head=(np.array([0.0, 0.0, 0.0]), 2.0), aligned=True,
            neck=(-2.0, 0.1), sources=sources,
        )  # fmt: skip
        pixel = (uv[new_faces].mean(axis=1) * 127).astype(int)
        painted_by = sources[pixel[:, 1], pixel[:, 0]]
        flank = np.abs(new_positions[new_faces].mean(axis=1)[:, 0]) > 0.5
        return painted_by, flank

    def test_the_side_photograph_paints_the_flank_of_a_hooded_head_that_the_head_picture_does_not_see(
        self, viewer
    ):
        painted_by, flank = self.baked(viewer, 4)  # a scarf or a hood, labelled clothes
        assert flank.sum() > 10
        assert (painted_by[flank] == 2).mean() > 0.5

    def test_the_side_photograph_does_not_paint_the_skin_of_the_face(self, viewer):
        painted_by, flank = self.baked(viewer, 11)
        assert flank.sum() > 10
        assert (
            painted_by[flank] == 2
        ).sum() == 0  # its tone is not the head picture's, and a border between them shows as a patch


class TestGrazingVisibility:
    SLOPE = 3.87  # depth change per unit of height: a surface whose normal faces the view at 0.25, just past the cutoff

    def seen(self, viewer):
        columns, rows = np.meshgrid(np.linspace(-0.3, 0.3, 40), np.linspace(-0.1, 0.1, 20))
        vertices = np.column_stack([columns.ravel(), rows.ravel(), self.SLOPE * rows.ravel()])
        index = np.arange(40 * 20).reshape(20, 40)
        faces = np.concatenate(
            [
                np.stack([index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, :-1].ravel()], axis=1),
                np.stack([index[:-1, 1:].ravel(), index[1:, 1:].ravel(), index[1:, :-1].ravel()], axis=1),
            ]
        )
        viewer.upload(vertices.astype(np.float32), faces.astype(np.uint32))
        rng = np.random.default_rng(5)
        points = np.column_stack(
            [rng.uniform(-0.28, 0.28, 4000), rng.uniform(-0.09, 0.09, 4000), np.zeros(4000)]
        )
        points[:, 2] = self.SLOPE * points[:, 1]
        normals = np.tile([0.0, -self.SLOPE, 1.0], (4000, 1)) / np.sqrt(1.0 + self.SLOPE**2)
        camera = labels.FrontCamera(scale=SIZE / 0.8, cx=0.0, cy=0.0, size=SIZE)
        photo = np.zeros((SIZE, SIZE, 3), np.uint8)
        _, weight = bake._seen_colours(points, normals, photo, camera, viewer, 0.004, None)
        return weight > 0

    def test_a_surface_turned_nearly_edge_on_is_seen_whole_and_not_in_dots(self, viewer):
        assert self.seen(viewer).mean() > 0.98


class TestVote:
    def line(self):
        return np.column_stack([np.linspace(0.0, 1.0, 81), np.zeros(81), np.zeros(81)])

    def test_scattered_acceptances_among_refusals_are_overruled(self):
        accepted = np.zeros(81, bool)
        accepted[::7] = True
        assert not bake._vote(self.line(), accepted).any()

    def test_a_lone_refusal_among_accepted_texels_is_overruled(self):
        accepted = np.ones(81, bool)
        accepted[40] = False
        assert bake._vote(self.line(), accepted).all()

    def test_a_clear_boundary_stays_where_it_is(self):
        accepted = np.arange(81) < 40
        voted = bake._vote(self.line(), accepted)
        assert voted[:25].all() and not voted[55:].any()


class TestHeadFill:
    def test_a_face_texel_nobody_saw_takes_the_skin_beside_it_and_not_the_nearer_hair(self):
        # along a line: skin (label 11) at 0..0.4, the unpainted face texel at 0.5, hair (label 2) at 0.55..1.0
        heights = np.linspace(0.0, 1.0, 21)
        points = np.column_stack([heights, np.zeros(21), np.zeros(21)])
        groups = np.where(heights < 0.45, bake.FACE_LABEL, 2).astype(np.int64)
        groups[10] = bake.FACE_LABEL  # the unpainted texel at 0.5: a face texel with hair closer than skin
        colours = np.where((groups == bake.FACE_LABEL)[:, None], [210.0, 160.0, 130.0], [30.0, 20.0, 10.0])
        painted = np.ones(21, bool)
        painted[10] = False
        head_group = np.ones(21, bool)
        filled = bake._fill_head(points, groups, colours, painted, head_group)
        assert np.abs(filled[10] - [210.0, 160.0, 130.0]).max() < 25.0


class TestPainter:
    def test_a_painter_replaces_the_baked_colour_in_proportion_to_its_weight(self, viewer):
        positions, faces = ball()
        face_labels = np.ones(len(faces), np.uint8)
        new_positions, new_faces, uv = bake.unwrap(positions, faces, face_labels, resolution=128)
        front = np.full((SIZE, SIZE, 3), (220, 30, 30), np.uint8)
        cameras = {'front': labels.fit_front_camera(positions, faces, disc(), viewer)}
        plain = bake.bake(new_positions, new_faces, uv, {'front': front}, cameras, viewer, 128)

        def painter(points, normals, baked):
            return np.full((len(points), 3), (0.0, 255.0, 0.0)), np.where(points[:, 1] > 0, 1.0, 0.0)

        painted = bake.bake(
            new_positions, new_faces, uv, {'front': front}, cameras, viewer, 128, painter=painter
        )
        centre = new_positions[new_faces].mean(axis=1)
        pixel = (uv[new_faces].mean(axis=1) * 127).astype(int)
        upper = centre[:, 1] > 0.2
        lower = centre[:, 1] < -0.2
        assert (painted[pixel[upper, 1], pixel[upper, 0]][:, 1] > 200).mean() > 0.9
        assert np.array_equal(
            painted[pixel[lower, 1], pixel[lower, 0]], plain[pixel[lower, 1], pixel[lower, 0]]
        )


class TestSmallFaces:
    def test_a_face_too_small_for_a_texel_takes_the_colour_of_the_nearest_painted_point(self):
        size = 64
        uv = np.array([[0.1, 0.1], [0.4, 0.1], [0.1, 0.4], [0.8, 0.8], [0.8004, 0.8], [0.8, 0.8004]])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        positions = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.1, 0.1, 0.0],
                [0.11, 0.1, 0.0],
                [0.1, 0.11, 0.0],
            ]
        )
        found, bary = bake.rasterise(uv, faces, size)
        covered = found >= 0
        assert (found[covered] == 0).all()  # the second face holds no texel's centre
        points = positions[faces[0]][None, :, :].mean(axis=1) + np.zeros((int(covered.sum()), 3))
        colours = np.tile([200.0, 30.0, 30.0], (int(covered.sum()), 1))
        texture = np.zeros((size, size, 3))
        texture[covered] = colours
        painted_texture, painted = bake.paint_small_faces(
            texture, covered, uv, faces, positions, points, colours, found
        )
        row, column = int(0.8 * size), int(0.8 * size)
        assert np.allclose(painted_texture[row, column], [200.0, 30.0, 30.0])
        assert painted[row, column] and not covered[row, column]
