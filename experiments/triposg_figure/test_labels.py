"""Fitting the front camera to a mask and carrying a picture's labels onto a mesh, on a sphere with a known answer."""

import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'clothes_reduce'))
glview = pytest.importorskip('glview', reason='needs an EGL context')

import labels  # noqa: E402 the path above is needed first

labels_module = labels

SIZE = 256


@pytest.fixture(scope='module')
def viewer():
    return glview.Viewer(SIZE)


def sphere(centre=(0.1, -0.2, 0.0), radius=0.5):
    ball = trimesh.creation.icosphere(subdivisions=4, radius=radius)
    return np.asarray(ball.vertices) + centre, np.asarray(ball.faces)


def disc(centre, radius):
    rows, columns = np.mgrid[:SIZE, :SIZE]
    return (columns - centre[0]) ** 2 + (rows - centre[1]) ** 2 <= radius**2


class TestCamera:
    def test_the_camera_puts_the_mesh_on_the_mask(self, viewer):
        positions, faces = sphere()
        mask = disc((140, 100), 50)  # a sphere of radius 0.5 is 100 px across at 100 px per unit
        camera = labels.fit_front_camera(positions, faces, mask, viewer)
        assert camera.scale == pytest.approx(100.0, rel=0.02)
        column, row = camera.project(np.array([[0.1, -0.2, 0.0]]))[0]
        assert column == pytest.approx(140, abs=1.5)
        assert row == pytest.approx(100, abs=1.5)

    def test_the_overlap_of_the_fit_is_reported(self, viewer):
        positions, faces = sphere()
        camera = labels.fit_front_camera(positions, faces, disc((140, 100), 50), viewer)
        assert camera.overlap > 0.97


class TestTransfer:
    def picture(self):
        """Label 1 left of column 128 and 2 right of it, inside a disc; 0 outside."""
        columns = np.tile(np.arange(SIZE), (SIZE, 1))
        inside = disc((128, 128), 60)
        return np.where(inside, np.where(columns < 128, 1, 2), 0).astype(np.uint8)

    def test_a_face_takes_the_label_of_the_pixels_it_covers(self, viewer):
        positions, faces = sphere(centre=(0.0, 0.0, 0.0), radius=0.6)
        camera = labels.fit_front_camera(positions, faces, self.picture() > 0, viewer)
        found, seen = labels.transfer_labels(positions, faces, self.picture(), camera, viewer)
        centre = positions[faces].mean(axis=1)
        front = seen & (centre[:, 2] > 0.2) & (np.abs(centre[:, 0]) > 0.1)
        assert front.sum() > 300
        assert (found[front & (centre[:, 0] < 0)] == 1).mean() > 0.98
        assert (found[front & (centre[:, 0] > 0)] == 2).mean() > 0.98

    def test_faces_the_camera_cannot_see_take_their_neighbours_label(self, viewer):
        positions, faces = sphere(centre=(0.0, 0.0, 0.0), radius=0.6)
        camera = labels.fit_front_camera(positions, faces, self.picture() > 0, viewer)
        found, seen = labels.transfer_labels(positions, faces, self.picture(), camera, viewer)
        centre = positions[faces].mean(axis=1)
        behind = (~seen) & (centre[:, 2] < -0.3) & (np.abs(centre[:, 0]) > 0.15)
        assert behind.sum() > 100
        agree = np.where(centre[behind, 0] < 0, 1, 2) == found[behind]
        assert agree.mean() > 0.85  # the two labels meet on the far side, where the spread fronts collide
        assert (found > 0).all()

    def test_the_face_count_of_the_answer_is_the_mesh(self, viewer):
        positions, faces = sphere()
        camera = labels.fit_front_camera(positions, faces, disc((140, 100), 50), viewer)
        found, seen = labels.transfer_labels(
            positions, faces, disc((140, 100), 50).astype(np.uint8), camera, viewer
        )
        assert len(found) == len(faces) == len(seen)

    def test_a_separate_hidden_piece_takes_the_label_of_the_nearest_labelled_surface(self, viewer):
        big_positions, big_faces = sphere(centre=(0.0, 0.0, 0.0), radius=0.6)
        small_positions, small_faces = sphere(
            centre=(-0.2, 0.0, -0.9), radius=0.1
        )  # behind the big sphere, joined to nothing
        positions = np.vstack([big_positions, small_positions])
        faces = np.vstack([big_faces, small_faces + len(big_positions)])
        camera = labels.fit_front_camera(positions, faces, self.picture() > 0, viewer)
        found, seen = labels.transfer_labels(positions, faces, self.picture(), camera, viewer)
        hidden_piece = np.arange(len(faces)) >= len(big_faces)
        assert not seen[hidden_piece].any()
        assert (found[hidden_piece] > 0).all()


class TestUnifySkin:
    def scene(self):
        positions, faces = sphere(centre=(0.0, 0.0, 0.0), radius=0.3)
        far_positions, far_faces = sphere(
            centre=(3.0, -5.0, 0.0), radius=0.3
        )  # far below, which also makes the figure tall as a head is small to
        return (
            np.vstack([positions, far_positions]),
            np.vstack([faces, far_faces + len(positions)]),
            len(faces),
        )

    def test_arm_and_leg_labels_in_the_head_become_the_face(self):
        positions, faces, near = self.scene()
        found = np.full(len(faces), 4, np.uint8)  # clothes
        found[:near] = 11
        found[0:200] = 14  # arm
        found[200:400] = 12  # leg
        found[near:] = 15  # an arm far from the head
        out = labels.unify_skin(positions, faces, found)
        assert (out[:near] == 11).all()
        assert (out[near:] == 15).all()

    def test_a_label_that_is_not_skin_stays(self):
        positions, faces, near = self.scene()
        found = np.full(len(faces), 11, np.uint8)
        found[10:50] = 2  # hair
        assert (labels.unify_skin(positions, faces, found)[10:50] == 2).all()

    def test_without_a_face_the_labels_are_unchanged(self):
        positions, faces, _ = self.scene()
        found = np.full(len(faces), 14, np.uint8)
        assert (labels.unify_skin(positions, faces, found) == found).all()


class TestHeadRegion:
    def figure(self):
        """A head of radius 0.1 at the top of a 1.8 tall figure and a torso of face-labelled skin below it: positions, faces, labels."""
        head, head_faces = sphere(centre=(0.0, 1.7, 0.0), radius=0.1)
        torso, torso_faces = sphere(centre=(0.0, 1.0, 0.0), radius=0.5)
        torso = torso * [1.0, 1.0, 0.5] + [0.0, 0.0, 0.0]
        positions = np.vstack([head, torso])
        faces = np.vstack([head_faces, torso_faces + len(head)])
        return positions, faces, np.full(len(faces), 11, np.uint8)

    def test_a_bare_torso_labelled_face_does_not_make_the_head_region_the_whole_figure(self):
        positions, faces, found = self.figure()
        centre, radius = labels.head_region(positions, faces, found)
        assert centre[1] > 1.55
        assert radius < 0.5

    def test_a_head_alone_is_unchanged(self):
        positions, faces = sphere(centre=(0.0, 1.7, 0.0), radius=0.1)
        found = np.full(len(faces), 11, np.uint8)
        far = np.vstack([positions, [[0.0, 0.0, 0.0]] * 3])  # a figure's feet make the height
        extra = np.array([[0, len(positions), len(positions) + 1]])
        centre, radius = labels.head_region(
            far, np.vstack([faces, extra]), np.append(found, 4).astype(np.uint8)
        )
        assert centre[1] == pytest.approx(1.7, abs=0.01)


class TestFaceCore:
    def test_garment_labels_within_the_core_become_the_face_and_others_stay(self):
        positions, faces, near = TestUnifySkin().scene()
        found = np.full(len(faces), 4, np.uint8)  # clothes, on the near sphere and the far one
        found[:near:2] = 11
        found[1:100:2] = 2  # hair
        out = labels.face_core(positions, faces, found, 0.7)
        assert (out[:near:2] == 11).all()
        assert (out[1:100:2] == 2).all()
        assert (out[101:near:2] == 11).all()  # a beard the segmenter called a jacket
        assert (out[near:] == 4).all()

    def test_without_a_face_the_labels_are_unchanged(self):
        positions, faces, _ = TestUnifySkin().scene()
        found = np.full(len(faces), 4, np.uint8)
        assert (labels.face_core(positions, faces, found, 0.7) == found).all()


class TestRegionTable:
    def test_each_class_present_is_listed_with_its_area_and_share_largest_first(self):
        positions = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]], float)
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        table = labels.region_table(positions, faces, np.array([4, 11]), {4: 0.85, 11: 0.5})
        assert [entry['class'] for entry in table] == ['upper-clothes', 'face']
        assert table[0]['area'] == pytest.approx(2.0)
        assert table[1]['area'] == pytest.approx(0.5)
        assert table[0]['share'] == pytest.approx(0.8)
        assert table[0]['roughness'] == 0.85
        assert sum(entry['faces'] for entry in table) == 2


class TestRelabelTrunk:
    """A flat torso of faces in a column, with an arm label on the flank faces and a shirt label elsewhere."""

    def scene(self):
        positions, faces, labels = [], [], []
        for row in range(6):
            for column in range(5):
                x, y = -0.4 + 0.2 * column, 0.2 * row
                base = len(positions)
                positions += [[x, y, 0], [x + 0.2, y, 0], [x, y + 0.2, 0], [x + 0.2, y + 0.2, 0]]
                faces += [[base, base + 1, base + 2], [base + 1, base + 3, base + 2]]
                labels += [4, 4]
        return np.array(positions, float), np.array(faces), np.array(labels, np.uint8)

    def joints(self):
        return {
            'left_shoulder': np.array([0.4, 1.0, 0.0]),
            'right_shoulder': np.array([-0.4, 1.0, 0.0]),
            'left_hip': np.array([0.2, 0.2, 0.0]),
            'right_hip': np.array([-0.2, 0.2, 0.0]),
        }

    def test_a_trunk_face_labelled_arm_takes_the_garment_beside_it(self):
        positions, faces, labels = self.scene()
        centre = positions[faces].mean(axis=1)
        flank = (centre[:, 0] > 0.2) & (centre[:, 0] < 0.38) & (centre[:, 1] > 0.3) & (centre[:, 1] < 0.9)
        labels = labels.copy()
        labels[flank] = 14
        out = labels_module.relabel_trunk(positions, faces, labels, **self.joints())
        assert flank.sum() > 3
        assert (out[flank] == 4).all()

    def test_an_arm_beyond_the_shoulders_keeps_its_label(self):
        positions, faces, labels = self.scene()
        centre = positions[faces].mean(axis=1)
        outside = centre[:, 0] > 0.38
        labels = labels.copy()
        labels[outside] = 14
        out = labels_module.relabel_trunk(positions, faces, labels, **self.joints())
        assert (out[outside] == 14).all()

    def test_a_region_with_no_garment_near_keeps_its_label(self):
        positions, faces, labels = self.scene()
        labels = np.full(len(faces), 14, np.uint8)
        out = labels_module.relabel_trunk(positions, faces, labels, **self.joints())
        assert (out == 14).all()


class TestSmallRegions:
    def strip(self, columns=100):
        """A strip of 2 * columns triangles, two rows of quads wide, all labelled 4; returns positions, faces and the faces' labels."""
        top = np.column_stack([np.arange(columns + 1), np.zeros(columns + 1), np.zeros(columns + 1)])
        bottom = np.column_stack([np.arange(columns + 1), np.ones(columns + 1), np.zeros(columns + 1)])
        positions = np.vstack([top, bottom])
        upper = np.arange(columns)
        faces = np.vstack(
            [
                np.column_stack([upper, upper + 1, upper + columns + 1]),
                np.column_stack([upper + 1, upper + columns + 2, upper + columns + 1]),
            ]
        )
        return positions, faces, np.full(len(faces), 4, np.uint8)

    def test_a_few_faces_of_another_label_take_the_label_round_them(self):
        positions, faces, face_labels = self.strip()
        face_labels[[*range(40, 45), *range(140, 145)]] = (
            12  # skin on a coat: the two triangles of five neighbouring quads
        )
        out = labels_module.absorb_small_regions(positions, faces, face_labels, minimum=30)
        assert (out == 4).all()

    def test_a_region_of_the_minimum_size_stays(self):
        positions, faces, face_labels = self.strip()
        island = [
            *range(40, 55),
            *range(140, 155),
        ]  # thirty faces: the two triangles of fifteen neighbouring quads
        face_labels[island] = 12
        out = labels_module.absorb_small_regions(positions, faces, face_labels, minimum=30)
        assert (out[island] == 12).all() and (np.delete(out, island) == 4).all()

    def test_a_piece_with_no_neighbour_keeps_its_label(self):
        positions, faces, face_labels = self.strip()
        lonely = np.array([[0, 5, 0], [1, 5, 0], [0, 6, 0]], float)
        positions = np.vstack([positions, lonely])
        faces = np.vstack([faces, [len(positions) - 3, len(positions) - 2, len(positions) - 1]])
        face_labels = np.append(face_labels, 12).astype(np.uint8)
        assert labels_module.absorb_small_regions(positions, faces, face_labels, minimum=30)[-1] == 12


class TestHeadVertices:
    def test_a_bare_torso_labelled_face_is_cut_back_to_the_head(self):
        positions, faces, found = TestHeadRegion().figure()
        chosen = labels.head_vertices(positions, faces, found)
        assert positions[chosen][:, 1].min() > 1.5
