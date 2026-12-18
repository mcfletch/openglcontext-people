"""Replacing the generated hand of an arm with a donor hand, on tubes with known answers."""

import handswap
import head_graft
import numpy as np
import pytest

SIDES = 16


def tube(start, end, radius, rings):
    """An open tube along x from ``start`` to ``end``: (positions, triangles) with faces turned outwards."""
    angles = np.linspace(0, 2 * np.pi, SIDES, endpoint=False)
    xs = np.linspace(start, end, rings)
    positions = np.array([[x, radius * np.cos(a), radius * np.sin(a)] for x in xs for a in angles])
    faces = []
    for r in range(rings - 1):
        for s in range(SIDES):
            a, b = r * SIDES + s, r * SIDES + (s + 1) % SIDES
            c, d = a + SIDES, b + SIDES
            faces += [(a, b, c), (b, d, c)]
    return positions, np.array(faces)


def arm():
    """An arm along x from 0 to 1.5 whose last half is the 'hand' (bone 5, skin label 14); the rest is bone 4."""
    positions, triangles = tube(0.0, 1.5, 0.1, 7)
    joints = np.zeros((len(positions), 4), int)
    joints[:] = [4, 3, 2, 1]
    joints[positions[:, 0] >= 0.74] = [5, 4, 3, 2]
    mesh = {
        'positions': positions,
        'normals': positions * [0, 1, 1] / 0.1,
        'uv': np.column_stack([positions[:, 0], positions[:, 1]]) / 2,
        'triangles': triangles,
        'joints': joints,
        'weights': np.tile([0.7, 0.3, 0.0, 0.0], (len(positions), 1)),
    }
    labels = np.full(len(triangles), 14, np.uint8)
    labels[positions[triangles].mean(axis=1)[:, 0] < 0.74] = 4  # a sleeve: not skin
    return mesh, labels


def donor():
    """A donor hand tube along x from 0 (its wrist, open) to 0.6, thicker than the arm: bone 40 weights."""
    positions, triangles = tube(0.0, 0.6, 0.15, 5)
    return handswap.Hand(
        positions,
        triangles,
        np.tile([40, 41, 0, 0], (len(positions), 1)),
        np.tile([0.8, 0.2, 0.0, 0.0], (len(positions), 1)),
    )


def open_loops_near(mesh, x, within=0.2):
    return [
        loop
        for loop in head_graft.boundary_loops(mesh['triangles'])
        if abs(mesh['positions'][loop][:, 0].mean() - x) < within
    ]


class TestHandFaces:
    def test_the_skin_faces_of_the_hand_bone_are_chosen_and_a_sleeve_is_not(self):
        mesh, labels = arm()
        chosen = handswap.hand_faces(mesh['triangles'], labels, mesh['joints'], 5)
        centre = mesh['positions'][mesh['triangles']].mean(axis=1)[:, 0]
        assert chosen.sum() > 0
        assert (centre[chosen] >= 0.7).all()
        labels[:] = 4
        assert handswap.hand_faces(mesh['triangles'], labels, mesh['joints'], 5).sum() == 0


class TestSwap:
    def run(self, mesh, labels, **kw):
        return handswap.swap_hand(
            mesh, labels, 5, np.array([0.75, 0, 0]), np.array([1.0, 0, 0]), donor(), np.zeros(3), 1.0, **kw
        )

    def test_the_hand_is_replaced_and_the_wrist_closed_by_a_strip(self):
        mesh, labels = arm()
        before = len(head_graft.boundary_loops(mesh['triangles']))
        merged, merged_labels, report = self.run(mesh, labels)
        assert report['joined'] and report['removed'] > 0 and report['strip'] > 0
        assert len(merged['triangles']) == len(merged_labels)
        assert not open_loops_near(merged, 0.75, 0.1)  # the wrist is closed
        assert before == 2
        assert (
            len(head_graft.boundary_loops(merged['triangles'])) == 2
        )  # the arm's start and the donor hand's tip

    def test_the_donor_hand_is_scaled_and_moved_to_the_wrist(self):
        mesh, labels = arm()
        merged, _, _ = handswap.swap_hand(
            mesh, labels, 5, np.array([0.75, 0, 0]), np.array([1.0, 0, 0]), donor(), np.zeros(3), 2.0
        )
        placed = merged['positions'][merged['joints'][:, 0] == 40]
        assert placed[:, 0].min() == pytest.approx(0.75)
        assert placed[:, 0].max() == pytest.approx(0.75 + 1.2)
        assert np.abs(placed[:, 1:]).max() == pytest.approx(0.3)

    def test_the_donors_weights_and_the_arms_stay_with_their_vertices(self):
        mesh, labels = arm()
        merged, _, _ = self.run(mesh, labels)
        donor_rows = merged['joints'][:, 0] == 40
        assert donor_rows.sum() == len(donor().positions)
        assert (merged['weights'][donor_rows][:, 0] == 0.8).all()
        assert merged['uv'].shape == (len(merged['positions']), 2)
        assert np.linalg.norm(merged['normals'][donor_rows], axis=1) == pytest.approx(1.0)

    def test_an_arm_with_no_hand_skin_is_left_alone(self):
        mesh, labels = arm()
        labels[:] = 4
        merged, merged_labels, report = self.run(mesh, labels)
        assert merged is mesh and report == {'removed': 0, 'joined': False}

    def test_no_open_edge_near_the_wrist_leaves_the_arm_alone(self):
        mesh, labels = arm()
        merged, _, report = handswap.swap_hand(
            mesh, labels, 5, np.array([5.0, 0, 0]), np.array([1.0, 0, 0]), donor(), np.zeros(3), 1.0
        )
        assert merged is mesh and not report['joined']


class TestDonorHand:
    def test_the_hand_triangles_of_a_side_are_taken_with_their_weights(self):
        positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0], [2, 1, 0]], float)
        triangles = np.array([[0, 1, 2], [1, 3, 2], [1, 4, 3], [4, 5, 3]])
        bones = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0], [2, 0, 0, 0]])
        weights = np.array([[1.0, 0, 0, 0]] * 6)
        names = ['root', 'leftHand', 'leftIndexProximal']
        hand = handswap.donor_hand(
            positions, triangles, bones, weights, names, 'left', lambda p, t, n: (p, t)
        )
        assert len(hand.triangles) == 4 and len(hand.positions) == 6
        assert (hand.joints[:, 0] == bones[:, 0]).all()
        none = handswap.donor_hand(
            positions, triangles, bones, weights, names, 'right', lambda p, t, n: (p, t)
        )
        assert len(none.triangles) == 0


class TestFreeBlock:
    def test_a_block_clear_of_the_charts_is_found_with_a_margin(self):
        covered = np.ones((64, 64), bool)
        covered[:, :20] = False  # the left of the atlas is empty
        row, column = handswap.free_block(covered, side=8, margin=2)
        assert column + 8 <= 18  # clear of the covered texels by the margin
        assert not covered[row : row + 8, column : column + 8].any()

    def test_a_full_atlas_gives_the_corner(self):
        assert handswap.free_block(np.ones((64, 64), bool), side=8) == (56, 56)


class TestSkinColour:
    def test_the_arm_colour_is_the_median_of_the_arm_faces_picture(self):
        picture = np.zeros((32, 32, 3), np.uint8)
        picture[:, :16] = (200, 150, 120)  # the arm's texels on the left
        picture[:, 16:] = (10, 10, 10)
        uv = np.vstack([[[0.1, 0.1], [0.3, 0.1], [0.2, 0.4]]] * 6 + [[[0.8, 0.8], [0.9, 0.8], [0.85, 0.9]]])
        faces = np.arange(21).reshape(7, 3)
        colour = handswap.skin_colour(picture, uv, faces, np.array([14] * 6 + [4]))
        assert colour == pytest.approx([200, 150, 120], abs=1)

    def test_few_arm_faces_fall_back_to_the_face_and_then_to_a_default(self):
        picture = np.full((32, 32, 3), 77, np.uint8)
        uv = np.tile([[0.5, 0.5], [0.6, 0.5], [0.5, 0.6]], (6, 1))
        faces = np.arange(18).reshape(6, 3)
        assert handswap.skin_colour(picture, uv, faces, np.full(6, 11)) == pytest.approx([77, 77, 77])
        assert handswap.skin_colour(picture, uv, faces, np.full(6, 4)).shape == (3,)


class TestRemnants:
    def test_a_skin_sliver_beyond_the_wrist_whose_bone_is_the_forearms_is_removed_too(self):
        mesh, labels = arm()
        centre = mesh['positions'][mesh['triangles']].mean(axis=1)[:, 0]
        mesh['joints'][:, 0] = 4  # every vertex leans on the forearm: nothing is the hand's by bone
        merged, _, report = handswap.swap_hand(
            mesh,
            labels,
            5,
            np.array([0.75, 0, 0]),
            np.array([1.0, 0, 0]),
            donor(),
            np.zeros(3),
            1.0,
            reach=1.0,
        )
        assert report['removed'] >= int(((centre > 0.75) & (labels == 14)).sum())
        assert report['removed'] > 0 and report['joined']
        assert (
            merged['positions'][:, 0].max() <= 0.75 + 0.6 + 1e-6
        )  # nothing of the generated hand is left beyond the donor's

    def test_clothes_beyond_the_wrist_are_not_removed(self):
        mesh, labels = arm()
        labels[:] = 4  # a sleeve over the hand and the arm
        merged, _, report = handswap.swap_hand(
            mesh, labels, 5, np.array([0.75, 0, 0]), np.array([1.0, 0, 0]), donor(), np.zeros(3), 1.0
        )
        assert merged is mesh and report['removed'] == 0


class TestSeams:
    def test_an_arm_split_along_a_texture_seam_still_gets_its_hand(self):
        mesh, labels = arm()
        positions, triangles = mesh['positions'], mesh['triangles'].copy()
        seam = np.arange(0, len(positions), SIDES)  # the first vertex of every ring
        copies = len(positions) + np.arange(len(seam))
        remap = np.arange(len(positions))
        remap[seam] = copies
        behind = (
            positions[triangles].mean(axis=1)[:, 2] < 0
        )  # the faces on one side of the seam read the copies
        triangles[behind] = remap[triangles[behind]]
        split = {
            key: np.vstack([value, value[seam]]) if key != 'triangles' else triangles
            for key, value in mesh.items()
        }
        merged, _, report = handswap.swap_hand(
            split, labels, 5, np.array([0.75, 0, 0]), np.array([1.0, 0, 0]), donor(), np.zeros(3), 1.0
        )
        assert report['joined'] and report['strip'] > 0
        assert len(merged['triangles']) > len(triangles) - report['removed']


class TestPalette:
    def test_the_cells_are_the_left_middle_and_right_thirds_of_the_square(self):
        cells = [handswap.cell_uv(100, 200, cell, 1000) for cell in range(3)]
        assert [c[0] for c in cells] == pytest.approx([0.2027, 0.208, 0.2133], abs=1e-4)
        five = [handswap.cell_uv(100, 200, cell, 1000, cells=5) for cell in range(5)]
        assert [c[0] for c in five] == pytest.approx([0.2016, 0.2048, 0.208, 0.2112, 0.2144], abs=1e-4)
        assert cells[0][1] == pytest.approx(0.108)

    def test_a_label_group_gives_its_median_and_a_missing_one_the_default(self):
        picture = np.zeros((32, 32, 3), np.uint8)
        picture[:, :16] = (10, 20, 30)
        uv = np.vstack([[[0.1, 0.1], [0.2, 0.1], [0.15, 0.3]]] * 6)
        faces = np.arange(18).reshape(6, 3)
        labels = np.full(6, 4)
        assert handswap.median_colour(
            picture, uv, faces, labels, ((4,),), np.array([1, 2, 3.0])
        ) == pytest.approx([10, 20, 30])
        assert handswap.median_colour(
            picture, uv, faces, labels, ((6,),), np.array([1, 2, 3.0])
        ) == pytest.approx([1, 2, 3])
