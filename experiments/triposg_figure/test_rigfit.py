"""Joints lifted onto a mesh, bone weights, and unposing, on shapes with known answers."""

import numpy as np
import pytest
import rigfit
import trimesh


def sphere(radius=0.5, centre=(0.0, 0.0, 0.0)):
    ball = trimesh.creation.icosphere(subdivisions=4, radius=radius)
    return np.asarray(ball.vertices) + centre, np.asarray(ball.faces)


class TestChord:
    def test_a_line_through_a_sphere_crosses_it_twice_front_first(self):
        positions, faces = sphere(0.5, (0.1, 0.0, 0.2))
        hits = rigfit.z_hits(positions, faces, 0.1, 0.0)
        assert len(hits) == 2
        assert hits[0] == pytest.approx(0.7, abs=0.01)
        assert hits[1] == pytest.approx(-0.3, abs=0.01)

    def test_a_line_beside_the_sphere_crosses_nothing(self):
        positions, faces = sphere()
        assert len(rigfit.z_hits(positions, faces, 2.0, 0.0)) == 0

    def test_the_chord_point_is_the_middle_of_the_sphere_along_the_view(self):
        positions, faces = sphere(0.5, (0.1, 0.2, -0.3))
        point = rigfit.chord_point(positions, faces, 0.15, 0.25)
        assert point == pytest.approx([0.15, 0.25, -0.3], abs=0.01)

    def test_a_line_just_outside_finds_the_nearest_line_that_hits(self):
        positions, faces = sphere(0.5)
        point = rigfit.chord_point(positions, faces, 0.55, 0.0, reach=0.1)
        assert point is not None and point[0] <= 0.5 + 1e-9
        assert rigfit.chord_point(positions, faces, 0.55, 0.0) is None

    def test_pixels_are_lifted_through_the_camera(self):
        class Camera:
            cx, cy, scale, size = 0.0, 0.0, 100.0, 200

        positions, faces = sphere(0.5)
        lifted = rigfit.lift_landmarks(
            np.array([[100.0, 100.0], [130.0, 70.0], [500.0, 500.0]]), Camera, positions, faces
        )
        assert lifted[0] == pytest.approx([0.0, 0.0, 0.0], abs=0.01)
        assert lifted[1][:2] == pytest.approx([0.3, 0.3], abs=0.01)
        assert np.isnan(lifted[2]).all()


class TestRotation:
    def test_a_rotation_takes_one_direction_to_another(self):
        for source, target in (([1, 0, 0], [0, 1, 0]), ([0, 0, 1], [1, 1, 0]), ([1, 2, 3], [-1, 0.5, 2])):
            turn = rigfit.rotation_between(np.array(source, float), np.array(target, float))
            moved = turn @ (np.array(source, float) / np.linalg.norm(source))
            assert moved == pytest.approx(np.array(target, float) / np.linalg.norm(target), abs=1e-9)
            assert turn @ turn.T == pytest.approx(np.eye(3), abs=1e-9)

    def test_the_same_direction_is_no_turn_and_the_opposite_is_a_half_turn(self):
        assert rigfit.rotation_between(np.array([0.0, 1, 0]), np.array([0.0, 2, 0])) == pytest.approx(
            np.eye(3)
        )
        half = rigfit.rotation_between(np.array([0.0, 1, 0]), np.array([0.0, -1, 0]))
        assert half @ [0, 1, 0] == pytest.approx([0, -1, 0], abs=1e-9)


class TestLevelRotation:
    def test_the_direction_is_taken_to_the_target_without_rolling_the_foot(self):
        source = np.array([0.062, -0.107, 0.11])
        target = np.array([0.007, -0.076, 0.147])
        turn = rigfit.rotation_level(source, target)
        assert turn @ (source / np.linalg.norm(source)) == pytest.approx(
            target / np.linalg.norm(target), abs=1e-9
        )
        assert turn @ turn.T == pytest.approx(np.eye(3), abs=1e-9)
        heading = np.arctan2(source[0], source[2])
        across = np.array([np.cos(heading), 0.0, -np.sin(heading)])  # level and across the foot
        assert (turn @ across)[1] == pytest.approx(0.0, abs=1e-9)

    def test_the_least_turn_rolls_the_same_foot(self):
        source = np.array([0.062, -0.107, 0.11])
        target = np.array([0.007, -0.076, 0.147])
        heading = np.arctan2(source[0], source[2])
        across = np.array([np.cos(heading), 0.0, -np.sin(heading)])
        assert (
            abs((rigfit.rotation_between(source, target) @ across)[1]) > 0.05
        )  # the roll a level turn does not have

    def test_a_bone_listed_as_level_is_turned_level_in_bone_turns(self):
        names = ['root', 'foot']
        posed = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        tails = np.array([[0.0, 0.0, 0.0], [0.062, -0.107, 0.11]])
        rest = posed.copy()
        rest_tails = np.array([[0.0, 0.0, 0.0], [0.007, -0.076, 0.147]])
        turns = rigfit.bone_turns(names, posed, tails, rest, rest_tails, [1], np.array([-1, 0]), level=(1,))
        heading = np.arctan2(0.062, 0.11)
        across = np.array([np.cos(heading), 0.0, -np.sin(heading)])
        assert (turns[1] @ across)[1] == pytest.approx(0.0, abs=1e-9)


class TestBoneRadii:
    def test_the_median_distance_to_the_segment_is_each_bones_thickness(self):
        rng = np.random.default_rng(2)
        wide = np.column_stack([rng.uniform(0, 1, 200), rng.normal(0, 0.3, 200), rng.normal(0, 0.0, 200)])
        thin = np.column_stack([rng.uniform(0, 1, 200), rng.normal(0, 0.04, 200), rng.normal(0, 0.0, 200)])
        positions = np.vstack([wide, thin])
        bones = np.array([[0, 0, 0, 0]] * 200 + [[1, 0, 0, 0]] * 200)
        weights = np.array([[1.0, 0, 0, 0]] * 400)
        heads = np.array([[0.0, 0, 0], [0.0, 0, 0]])
        tails = np.array([[1.0, 0, 0], [1.0, 0, 0]])
        radii = rigfit.bone_radii(positions, heads, tails, bones, weights, 3)
        assert radii[0] == pytest.approx(0.2, abs=0.04) and radii[1] == pytest.approx(0.027, abs=0.01)
        assert radii[2] == 0.08  # no vertex leans on it

    def test_a_wide_trunk_keeps_its_flank_against_an_arm_hanging_beside_it(self):
        posed = np.array([[0.0, 0, 0], [0.0, 0, 0], [0.25, 0, 0]])
        tails = np.array(
            [[0.0, 0, 0], [0.0, 1.0, 0], [0.25, 1.0, 0]]
        )  # a trunk axis at x = 0 and an arm axis at x = 0.25
        flank = np.array([[0.17, 0.5, 0.0]])  # 17 cm from the trunk's axis and 8 cm from the arm's
        plain, _ = rigfit.bone_weights(flank, posed, tails, [1, 2], influences=1)
        thick, _ = rigfit.bone_weights(
            flank, posed, tails, [1, 2], influences=1, radii=np.array([0.1, 0.3, 0.05])
        )
        assert plain[0, 0] == 2 and thick[0, 0] == 1


class TestBodyFrame:
    def test_a_coordinate_in_the_frame_carries_to_a_body_of_other_proportions(self):
        origin, axes = rigfit.body_frame(
            np.array([0.0, 1, 0]), np.array([0.0, 2, 0]), np.array([0.2, 2, 0]), np.array([-0.2, 2, 0])
        )
        assert axes[:, 0] == pytest.approx([0, 1, 0])
        assert axes[:, 1] == pytest.approx([0.4, 0, 0])
        assert axes[:, 2] == pytest.approx([0, 0, 1])  # forward is +z for a body facing the viewer
        wide = rigfit.body_frame(
            np.array([0.0, 1, 0]), np.array([0.0, 3, 0]), np.array([0.5, 3, 0]), np.array([-0.5, 3, 0])
        )
        point = np.linalg.solve(axes, np.array([0.0, 1.5, 0.3]) - origin)
        assert wide[0] + wide[1] @ point == pytest.approx(
            [0.0, 2.0, 0.6], abs=1e-9
        )  # up and forward scaled by the longer trunk


class Arm:
    """A two-bone chain along +x, bent at the elbow in the photograph and straight in the A pose, with a tube of vertices round it."""

    names = ['root', 'upper', 'lower']
    parent = np.array([-1, 0, 1])
    posed = np.array([[0.0, 0, 0], [0.0, 0, 0], [1.0, 0, 0]])
    tails = np.array([[0.0, 0, 0], [1.0, 0, 0], [1.0, 1.0, 0]])  # the lower arm points up in the photograph
    rest = np.array([[0.0, 0, 0], [0.0, 0, 0], [1.0, 0, 0]])
    rest_tails = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]])  # and along x in the A pose

    def vertices(self):
        rng = np.random.default_rng(8)
        upper = np.column_stack(
            [rng.uniform(0.0, 1.0, 400), rng.normal(0, 0.05, 400), rng.normal(0, 0.05, 400)]
        )
        lower = np.column_stack(
            [1.0 + rng.normal(0, 0.05, 400), rng.uniform(0.0, 1.0, 400), rng.normal(0, 0.05, 400)]
        )
        return np.vstack([upper, lower])


class TestWeights:
    def test_each_vertex_takes_its_nearest_segments_and_the_weights_sum_to_one(self):
        arm = Arm()
        positions = arm.vertices()
        bones, weights = rigfit.bone_weights(positions, arm.posed, arm.tails, [1, 2], influences=2)
        assert weights.sum(axis=1) == pytest.approx(1.0)
        assert (bones[:400, 0] == 1).mean() > 0.9  # the upper bone's own vertices lean on it
        assert (bones[400:, 0] == 2).mean() > 0.9

    def test_a_farther_bone_weighs_less(self):
        arm = Arm()
        bones, weights = rigfit.bone_weights(
            np.array([[0.5, 0.0, 0.0]]), arm.posed, arm.tails, [1, 2], influences=2
        )
        assert bones[0, 0] == 1 and weights[0, 0] > weights[0, 1]


class TestMergeBone:
    def test_the_sources_weight_goes_to_the_target_on_the_chosen_vertices_only(self):
        bones = np.array([[1, 2, 0, 0], [1, 2, 0, 0]])
        weights = np.array([[0.6, 0.4, 0.0, 0.0], [0.6, 0.4, 0.0, 0.0]])
        out_bones, out = rigfit.merge_bone(
            bones, weights, np.array([True, False]), source=2, target=1, count=4
        )
        assert out_bones[0, 0] == 1 and out[0, 0] == pytest.approx(1.0)
        assert 2 not in out_bones[0][out[0] > 0]
        assert out[1][list(out_bones[1]).index(2)] == pytest.approx(0.4)


class TestSmoothWeights:
    def strip(self):
        """A flat strip of 12 vertices in a row, the first six on bone 0 and the rest on bone 1: a hard change."""
        positions = np.array([[i, j, 0.0] for i in range(12) for j in (0, 1)])
        triangles = np.array(
            [[2 * i, 2 * i + 1, 2 * i + 2] for i in range(11)]
            + [[2 * i + 1, 2 * i + 3, 2 * i + 2] for i in range(11)]
        )
        bones = np.array([[0, 1, 2, 3] if i < 6 else [1, 0, 2, 3] for i in range(12) for _ in (0, 1)])
        weights = np.array([[1.0, 0.0, 0.0, 0.0]] * 24)
        return positions, triangles, bones, weights

    def test_a_hard_change_of_bone_becomes_a_gradient_over_the_surface(self):
        positions, triangles, bones, weights = self.strip()
        out_bones, out = rigfit.smooth_weights(positions, triangles, bones, weights, count=4, iterations=6)
        share = lambda row: out[row][list(out_bones[row]).index(0)] if 0 in out_bones[row] else 0.0  # noqa: E731
        assert share(0) > 0.95 and share(23) < 0.05
        assert 0.05 < share(11) < 0.95 or 0.05 < share(12) < 0.95
        assert out.sum(axis=1) == pytest.approx(1.0)

    def test_the_two_sides_of_a_seam_get_the_same_weights(self):
        positions, triangles, bones, weights = self.strip()
        positions = np.vstack([positions, positions[10:14]])  # copies of four vertices, as at a texture seam
        bones = np.vstack([bones, bones[10:14]])
        weights = np.vstack([weights, weights[10:14]])
        triangles = np.vstack([triangles, [[24, 25, 26]]])
        out_bones, out = rigfit.smooth_weights(positions, triangles, bones, weights, count=4)
        assert (out_bones[10:14] == out_bones[24:28]).all() and out[10:14] == pytest.approx(out[24:28])


class TestShareWeights:
    def layers(self):
        """Two parallel sheets 2 cm apart, one weighted to bone 1 and the other to bone 2, over a strip so that they lie in the same places."""
        rng = np.random.default_rng(3)
        count = 1500
        under = np.column_stack([rng.uniform(0, 1, count), rng.uniform(0, 1, count), np.zeros(count)])
        over = np.column_stack([rng.uniform(0, 1, count), rng.uniform(0, 1, count), np.full(count, 0.02)])
        positions = np.vstack([under, over])
        bones = np.array([[1, 0, 0, 0]] * count + [[2, 0, 0, 0]] * count)
        weights = np.array([[1.0, 0, 0, 0]] * (2 * count))
        return positions, bones, weights

    def share(self, bones, weights, row, bone):
        return weights[row][list(bones[row]).index(bone)] if bone in bones[row] else 0.0

    def test_two_layers_a_little_apart_come_to_the_same_weights(self):
        positions, bones, weights = self.layers()
        out_bones, out = rigfit.share_weights(
            positions, bones, weights, 4, radius=0.06, iterations=3, neighbours=60
        )
        mixed = [self.share(out_bones, out, row, 1) for row in range(0, 1500, 25)] + [
            self.share(out_bones, out, 1500 + row, 1) for row in range(0, 1500, 25)
        ]
        assert all(0.25 < value < 0.75 for value in mixed)  # both sheets lean on both bones, about equally

    def test_layers_far_apart_keep_their_own_weights(self):
        positions, bones, weights = self.layers()
        positions[1500:, 2] = 1.0  # a metre of air between them
        out_bones, out = rigfit.share_weights(positions, bones, weights, 4, radius=0.05)
        assert self.share(out_bones, out, 0, 1) == pytest.approx(1.0)
        assert self.share(out_bones, out, 1500, 2) == pytest.approx(1.0)

    def test_the_weights_stay_a_distribution_over_at_most_four_bones(self):
        positions, bones, weights = self.layers()
        out_bones, out = rigfit.share_weights(positions, bones, weights, 4, radius=0.05)
        assert out.sum(axis=1) == pytest.approx(1.0) and out_bones.shape == (3000, 4)


class TestRigidHead:
    def test_everything_above_the_height_is_the_head_and_a_band_below_it_is_shared(self):
        positions = np.array([[0, 1.5, 0], [0, 1.02, 0], [0, 0.9, 0], [0, 0.5, 0]], float)
        bones = np.array([[3, 2, 1, 0]] * 4)
        weights = np.array([[0.7, 0.3, 0.0, 0.0]] * 4)
        joints, share = rigfit.rigid_above(positions, bones, weights, bone=5, height=1.0, fade=0.2, count=6)
        assert joints[0, 0] == 5 and share[0, 0] == pytest.approx(1.0)
        assert 5 in joints[1] and share[1][list(joints[1]).index(5)] > 0.8
        part = share[2][list(joints[2]).index(5)]
        assert 0.3 < part < 0.7
        assert 5 not in joints[3] or share[3][list(joints[3]).index(5)] == 0.0
        assert share.sum(axis=1) == pytest.approx(1.0)


class TestWeightRestrictions:
    def test_an_excluded_bone_carries_no_skin(self):
        arm = Arm()
        positions = arm.vertices()
        bones, weights = rigfit.bone_weights(
            positions, arm.posed, arm.tails, [0, 1, 2], influences=2, exclude=(0,)
        )
        assert not (bones[weights > 0] == 0).any()

    def test_a_restricted_vertex_uses_only_the_bones_it_may(self):
        arm = Arm()
        positions = np.array(
            [[1.0, 0.5, 0.0], [0.5, 0.0, 0.0]]
        )  # the first is nearest the lower bone, the second the upper
        rows = np.array([True, False])
        bones, weights = rigfit.bone_weights(
            positions, arm.posed, arm.tails, [1, 2], influences=2, restrictions=((rows, (1,)),)
        )
        assert bones[0][weights[0] > 0].tolist() == [1]
        assert weights[0].sum() == pytest.approx(1.0)
        assert bones[1, 0] == 1


class TestUnpose:
    def setup_method(self):
        arm = Arm()
        self.arm = arm
        self.turns = rigfit.bone_turns(
            arm.names, arm.posed, arm.tails, arm.rest, arm.rest_tails, [0, 1, 2], arm.parent
        )

    def test_each_bone_turns_its_photographed_direction_to_its_a_pose_direction(self):
        lower = self.turns[2] @ (self.arm.tails[2] - self.arm.posed[2])
        assert lower / np.linalg.norm(lower) == pytest.approx([1.0, 0.0, 0.0], abs=1e-9)
        assert self.turns[1] == pytest.approx(np.eye(3))

    def test_skinning_the_unposed_mesh_gives_the_photographed_mesh_back(self):
        positions = self.arm.vertices()
        normals = np.tile([0.0, 0.0, 1.0], (len(positions), 1))
        bones, weights = rigfit.bone_weights(
            positions, self.arm.posed, self.arm.tails, [1, 2], influences=2, falloff=0.2
        )
        rest_positions, rest_normals = rigfit.unpose(
            positions, normals, bones, weights, self.turns, self.arm.posed, self.arm.rest
        )
        again = rigfit.skin(rest_positions, bones, weights, self.turns, self.arm.posed, self.arm.rest)
        assert again == pytest.approx(positions, abs=1e-9)
        assert np.linalg.norm(rest_normals, axis=1) == pytest.approx(1.0)

    def test_the_lower_arm_is_straightened_and_the_upper_arm_left_alone(self):
        positions = self.arm.vertices()
        normals = np.tile([0.0, 0.0, 1.0], (len(positions), 1))
        bones, weights = rigfit.bone_weights(
            positions, self.arm.posed, self.arm.tails, [1, 2], influences=2, falloff=0.02
        )
        rest_positions, _ = rigfit.unpose(
            positions, normals, bones, weights, self.turns, self.arm.posed, self.arm.rest
        )
        lower = rest_positions[400:]
        assert lower[:, 0].min() > 1.0 - 0.2 and lower[:, 0].max() > 1.8  # stretched out along x
        assert np.abs(lower[:, 1]).max() < 0.3
        upper = rest_positions[:400]
        assert np.median(np.linalg.norm(upper - positions[:400], axis=1)) < 0.02


class TestLegsUnderTheHips:
    def test_knees_ankles_and_toes_take_the_hips_depth_plus_the_donors_offset_scaled(self):
        fit = TestFit()
        names, _, donor = fit.donor()
        joints = fit.joints(1.0)
        for side in ('left', 'right'):  # lifted through a skirt, the legs come out far in front
            for landmark in ('knee', 'ankle', 'foot_index'):
                joints[f'{side}_{landmark}'] = joints[f'{side}_{landmark}'] + [0.0, 0.0, 0.3]
        out = rigfit._legs_under_the_hips(names, donor, joints)
        assert out['left_knee'][2] == pytest.approx(
            0.03, abs=1e-6
        )  # the donor's knee is 3 cm in front of its hips
        assert out['left_foot_index'][2] == pytest.approx(0.14, abs=1e-6)
        assert out['left_knee'][:2] == pytest.approx(joints['left_knee'][:2])

    def test_a_given_depth_replaces_the_hips_chord_and_the_legs_hang_from_it(self):
        fit = TestFit()
        names, _, donor = fit.donor()
        joints = fit.joints(1.0)
        for key in ('left_hip', 'right_hip'):
            joints[key] = joints[key] + [0.0, 0.0, 0.2]  # the pelvis chord came out well in front
        out = rigfit._legs_under_the_hips(names, donor, joints, depth=-0.04)
        assert out['left_hip'][2] == pytest.approx(-0.04) and out['right_hip'][2] == pytest.approx(-0.04)
        assert out['left_knee'][2] == pytest.approx(
            -0.04 + 0.03, abs=0.004
        )  # the donor offset of the knee from its hips, scaled by the trunk

    def test_a_longer_trunk_scales_the_offsets(self):
        fit = TestFit()
        names, _, donor = fit.donor()
        small = rigfit._legs_under_the_hips(names, donor, fit.joints(1.0))
        large = rigfit._legs_under_the_hips(names, donor, fit.joints(2.0))
        assert large['left_foot_index'][2] == pytest.approx(2 * small['left_foot_index'][2], abs=1e-6)


class TestFit:
    def donor(self):
        names = ['root', 'hips', 'leftUpperLeg', 'leftLowerLeg', 'leftFoot', 'leftToes', 'rightUpperLeg', 'rightLowerLeg', 'rightFoot', 'rightToes',
                 'spine', 'chest', 'upperChest', 'leftShoulder', 'rightShoulder', 'leftUpperArm', 'leftLowerArm', 'leftHand',
                 'rightUpperArm', 'rightLowerArm', 'rightHand', 'neck', 'head']  # fmt: skip
        parent = np.array([-1, 0, 1, 2, 3, 4, 1, 6, 7, 8, 1, 10, 11, 12, 12, 13, 15, 16, 14, 18, 19, 12, 21])
        heads = np.array([
            [0, 0, 0], [0, 0.87, 0], [0.1, 0.87, 0], [0.14, 0.47, 0.03], [0.18, 0.07, 0.02], [0.18, 0.01, 0.14],
            [-0.1, 0.87, 0], [-0.14, 0.47, 0.03], [-0.18, 0.07, 0.02], [-0.18, 0.01, 0.14],
            [0, 0.95, -0.02], [0, 1.02, -0.01], [0, 1.09, 0], [0.02, 1.34, 0.02], [-0.02, 1.34, 0.02],
            [0.17, 1.32, 0.02], [0.33, 1.14, 0.02], [0.45, 1.01, 0.18], [-0.17, 1.32, 0.02], [-0.33, 1.14, 0.02], [-0.45, 1.01, 0.18],
            [0, 1.41, 0], [0, 1.51, 0.04],
        ])  # fmt: skip
        return names, parent, heads

    def joints(self, scale=1.0):
        names, parent, donor = self.donor()
        index = {n: i for i, n in enumerate(names)}
        j = {}
        for side, sign, mp in (('left', 1, 'left'), ('right', -1, 'right')):
            for bone, joint in (
                ('UpperLeg', 'hip'),
                ('LowerLeg', 'knee'),
                ('Foot', 'ankle'),
                ('UpperArm', 'shoulder'),
                ('LowerArm', 'elbow'),
                ('Hand', 'wrist'),
            ):
                j[f'{mp}_{joint}'] = donor[index[side + bone]] * scale
            j[f'{mp}_foot_index'] = donor[index[side + 'Toes']] * scale
            for finger in ('pinky', 'index', 'thumb'):
                j[f'{mp}_{finger}'] = donor[index[side + 'Hand']] * scale + [sign * 0.03, 0, 0.05]
            j[f'{mp}_ear'] = np.array([sign * 0.08, 1.52, 0.0]) * scale
        return j

    def test_the_donor_fitted_to_its_own_joints_comes_back(self):
        names, parent, donor = self.donor()
        heads, tails, body = rigfit.fit_posed_heads(names, donor, self.joints(), floor=0.0)
        used = np.array(body)
        assert heads[used] == pytest.approx(
            donor[used], abs=0.06
        )  # the head moves toward the ears; the rest are the donor's own
        assert len(body) == len(names)

    def test_a_taller_figure_scales_the_trunk_and_keeps_the_lengths_in_the_a_pose(self):
        names, parent, donor = self.donor()
        heads, tails, body = rigfit.fit_posed_heads(names, donor, self.joints(1.2), floor=0.0)
        rest = rigfit.a_pose_heads(names, parent, donor, heads, body)
        index = {n: i for i, n in enumerate(names)}
        for bone in ('leftLowerArm', 'leftHand', 'rightLowerLeg', 'neck'):
            length = np.linalg.norm(rest[index[bone]] - rest[parent[index[bone]]])
            assert length == pytest.approx(
                np.linalg.norm(heads[index[bone]] - heads[parent[index[bone]]]), rel=1e-6
            )
        assert (
            heads[index['chest']][1] > donor[index['chest']][1] * 1.1
        )  # the trunk was stretched with the body
        direction = rest[index['leftLowerArm']] - rest[index['leftUpperArm']]
        donor_direction = donor[index['leftLowerArm']] - donor[index['leftUpperArm']]
        assert direction / np.linalg.norm(direction) == pytest.approx(
            donor_direction / np.linalg.norm(donor_direction), abs=1e-6
        )
