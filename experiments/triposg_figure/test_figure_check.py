"""Checking a rigged figure automatically, on tube figures built round the donor skeleton."""

import figure_check
import numpy as np
import pytest
import rigfit

bodyshape = pytest.importorskip('openglcontext_people.bodyshape')


@pytest.fixture(scope='module')
def skeleton():
    from openglcontext_people.rigging import Rig

    try:
        shaper = bodyshape.Shaper(None)
        rig = Rig.load(shaper.data)
    except (OSError, KeyError, ValueError):  # the donor data is not fetched
        pytest.skip('the donor rig data is not fetched')
    return rig, rig.heads(shaper.shape(bodyshape.Macros()))


def tubes(rig, heads, radius=0.05, sides=8, rings=4):
    """A mesh of a tube round each body bone's segment, each tube skinned wholly to its bone: a figure that deforms without a fault."""
    index = {name: i for i, name in enumerate(rig.names)}
    positions, normals, triangles, joints = [], [], [], []
    for name, child in rigfit.PRIMARY.items():
        if name == 'root' or name not in index:
            continue
        head, tail = heads[index[name]], heads[index[child]]
        axis = tail - head
        length = np.linalg.norm(axis)
        axis = axis / max(length, 1e-9)
        helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        a = np.cross(axis, helper)
        a /= np.linalg.norm(a)
        b = np.cross(axis, a)
        base = len(positions)
        for ring in range(rings):
            centre = head + axis * length * (
                0.06 + 0.88 * ring / (rings - 1)
            )  # short of the joints, so tubes of neighbouring bones do not share vertices
            for side in range(sides):
                angle = 2 * np.pi * side / sides
                out = np.cos(angle) * a + np.sin(angle) * b
                positions.append(centre + radius * out)
                normals.append(out)
                joints.append(index[name])
        for ring in range(rings - 1):
            for side in range(sides):
                p, q = base + ring * sides + side, base + ring * sides + (side + 1) % sides
                triangles += [(p, q, p + sides), (q, q + sides, p + sides)]
    joints = np.array(joints)
    return {
        'positions': np.array(positions),
        'normals': np.array(normals),
        'triangles': np.array(triangles),
        'joints': np.column_stack([joints, np.zeros((len(joints), 3), int)]),
        'weights': np.tile([1.0, 0.0, 0.0, 0.0], (len(joints), 1)),
    }


class TestPoses:
    def test_a_pointed_bone_ends_up_pointing_where_it_was_asked(self, skeleton):
        rig, heads = skeleton
        index = {name: i for i, name in enumerate(rig.names)}
        local = figure_check.pose_rotations(rig, heads, figure_check.POSES['arms_up'])
        mesh = tubes(rig, heads)
        posed, _ = figure_check.skin_pose(
            rig, heads, local, mesh['positions'], mesh['normals'], mesh['joints'], mesh['weights']
        )
        rows = mesh['joints'][:, 0] == index['leftLowerArm']
        along = posed[rows][-1] - posed[rows][0]
        assert along[1] / np.linalg.norm(along) > 0.9  # the forearm points up

    def test_the_rest_pose_leaves_the_mesh_where_it_is(self, skeleton):
        rig, heads = skeleton
        mesh = tubes(rig, heads)
        identity = np.tile([0.0, 0.0, 0.0, 1.0], (len(rig.names), 1))
        posed, _ = figure_check.skin_pose(
            rig, heads, identity, mesh['positions'], mesh['normals'], mesh['joints'], mesh['weights']
        )
        assert np.allclose(posed, mesh['positions'], atol=1e-5)

    def test_a_turn_moves_what_hangs_from_the_bone_and_nothing_else(self, skeleton):
        rig, heads = skeleton
        index = {name: i for i, name in enumerate(rig.names)}
        local = figure_check.pose_rotations(rig, heads, [('turn', 'leftUpperLeg', 'x', 90.0)])
        mesh = tubes(rig, heads)
        posed, _ = figure_check.skin_pose(
            rig, heads, local, mesh['positions'], mesh['normals'], mesh['joints'], mesh['weights']
        )
        moved = np.linalg.norm(posed - mesh['positions'], axis=1) > 1e-3
        legs = np.isin(
            mesh['joints'][:, 0],
            [index['leftUpperLeg'], index['leftLowerLeg'], index['leftFoot'], index['leftToes']],
        )
        assert moved[legs].mean() > 0.9 and not moved[~legs].any()


class TestCheck:
    def test_a_figure_that_deforms_without_a_fault_passes_every_pose(self, skeleton):
        rig, heads = skeleton
        report = figure_check.check_figure(rig, heads, tubes(rig, heads))
        stretch = [f for f in report['flags'] if f['code'] in ('stretch', 'collapse', 'inversion', 'spike')]
        assert not stretch

    def test_a_vertex_left_to_the_wrong_bone_is_flagged_as_stretched_in_the_pose_that_shows_it(
        self, skeleton, monkeypatch
    ):
        monkeypatch.setitem(
            figure_check.LIMITS, 'stretch', (0.002, 0.01)
        )  # the corpus limit is for whole figures; this damage is eight vertices
        rig, heads = skeleton
        index = {name: i for i, name in enumerate(rig.names)}
        mesh = tubes(rig, heads)
        rows = np.nonzero(mesh['joints'][:, 0] == index['leftLowerArm'])[0][
            -8:
        ]  # the last ring of the forearm
        mesh['joints'][rows, 0] = index['rightUpperLeg']
        report = figure_check.check_figure(rig, heads, mesh)
        codes = {(f['code'], f['pose']) for f in report['flags'] if f['severity'] == 'error'}
        assert ('stretch', 'arms_up') in codes and not report['ok']

    def test_the_body_under_the_clothes_found_outside_them_is_flagged_and_inside_it_is_not(self, skeleton):
        rig, heads = skeleton
        figure = tubes(rig, heads, radius=0.05)
        inside = tubes(rig, heads, radius=0.03)
        outside = tubes(rig, heads, radius=0.08)
        good = figure_check.check_figure(rig, heads, figure, under=inside)
        bad = figure_check.check_figure(rig, heads, figure, under=outside)
        assert not [f for f in good['flags'] if f['code'] in ('exposure', 'exposure_pose')]
        assert [f for f in bad['flags'] if f['code'] == 'exposure' and f['severity'] == 'error']

    def test_a_figure_leaning_over_its_feet_is_flagged(self, skeleton):
        rig, heads = skeleton
        mesh = tubes(rig, heads)
        leaning = {
            **mesh,
            'positions': mesh['positions'] + np.where(mesh['positions'][:, 1:2] > 1.0, 0.45, 0.0) * [0, 0, 1],
        }
        report = figure_check.check_figure(rig, heads, leaning, poses={})
        assert [f for f in report['flags'] if f['code'] == 'lean']

    def test_a_bone_off_the_middle_of_its_body_is_flagged(self, skeleton):
        rig, heads = skeleton
        index = {name: i for i, name in enumerate(rig.names)}
        mesh = tubes(rig, heads)
        rows = mesh['joints'][:, 0] == index['leftLowerLeg']
        shifted = mesh['positions'].copy()
        shifted[rows, 2] -= 0.2  # the leg's vertices sit 20 cm behind its bone, four times the tube's radius
        report = figure_check.check_figure(rig, heads, {**mesh, 'positions': shifted}, poses={})
        assert [f for f in report['flags'] if f['code'] == 'bone_offset' and f['severity'] == 'error']

    def test_skin_beyond_a_limb_bones_tail_is_not_what_the_bone_is_judged_by(self, skeleton):
        rig, heads = skeleton
        index = {name: i for i, name in enumerate(rig.names)}
        mesh = tubes(rig, heads, rings=12)
        head, tail = heads[index['leftLowerLeg']], heads[index['leftFoot']]
        axis = (tail - head) / np.linalg.norm(tail - head)
        beyond = (
            tail + 0.05 * axis + [0.0, 0.0, 0.2]
        )  # the foot, which the hand or foot swap replaces, well to one side of the shin's line
        extra = np.tile(beyond, (600, 1)) + np.random.default_rng(3).normal(0, 0.01, (600, 3))
        joints = np.column_stack([np.full(600, index['leftLowerLeg']), np.zeros((600, 3), int)])
        grown = {
            **mesh,
            'positions': np.vstack([mesh['positions'], extra]),
            'joints': np.vstack([mesh['joints'], joints]),
            'weights': np.vstack([mesh['weights'], np.tile([1.0, 0.0, 0.0, 0.0], (600, 1))]),
        }
        report = figure_check.check_figure(
            rig, heads, grown, poses={}, skin=np.ones(len(grown['positions']), bool)
        )
        assert not [f for f in report['flags'] if f['code'] == 'bone_offset']

    def test_the_report_is_plain_data(self, skeleton):
        import json

        rig, heads = skeleton
        report = figure_check.check_figure(
            rig, heads, tubes(rig, heads), poses={'arms_up': figure_check.POSES['arms_up']}
        )
        assert set(report) == {'ok', 'errors', 'warnings', 'flags', 'measures'}
        json.dumps(report)


class TestOutliers:
    def reports(self, values):
        return {f'figure{k}': {'measures': {'stretch:walk': value}} for k, value in enumerate(values)}

    def test_a_figure_far_above_the_rest_of_the_batch_is_found_and_ranked(self):
        found = figure_check.outliers(
            self.reports([0.0010, 0.0012, 0.0011, 0.0009, 0.0013, 0.0010, 0.0100, 0.0200])
        )
        assert [name for name, _, _ in found['stretch:walk']] == ['figure7', 'figure6']

    def test_a_batch_without_spread_or_too_small_has_no_outliers(self):
        assert figure_check.outliers(self.reports([0.01] * 8)) == {}
        assert figure_check.outliers(self.reports([0.0, 1.0, 0.0])) == {}

    def test_a_figure_far_below_the_rest_is_not_an_outlier(self):
        assert figure_check.outliers(self.reports([0.5, 0.52, 0.49, 0.51, 0.5, 0.48, 0.0])) == {}


class TestTexture:
    def sheet(self):
        """A grid of garment faces over a 64 pixel atlas, with a few skin faces: positions, triangles, uv, labels."""
        positions, triangles, uv, labels = [], [], [], []
        for row in range(20):
            for column in range(20):
                base = len(positions)
                x, y = column * 0.02, row * 0.02
                positions += [[x, y, 0], [x + 0.02, y, 0], [x, y + 0.02, 0]]
                triangles.append([base, base + 1, base + 2])
                point = [(column + 0.3) / 20, (row + 0.3) / 20]
                uv += [point, point, point]
                labels.append(4)
        return np.array(positions), np.array(triangles), np.array(uv), np.array(labels)

    def atlas(self, patch=None):
        picture = np.full((64, 64, 3), (60, 90, 160), np.uint8)  # a blue shirt
        if patch is not None:
            picture[patch] = (200, 150, 120)  # skin
        return picture

    def test_a_clean_shirt_has_neither_patchiness_nor_skin(self):
        positions, triangles, uv, labels = self.sheet()
        labels = labels.copy()
        labels[:20] = 14  # the skin faces, coloured as the arm
        atlas = self.atlas(np.s_[:3, :])
        report = figure_check.check_texture(positions, triangles, uv, atlas, labels, 1.7)
        assert report['measures']['patchiness'] == 0.0 and report['measures']['skin_on_garment'] == 0.0

    def test_skin_coloured_garment_faces_among_blue_ones_are_flagged(self):
        positions, triangles, uv, labels = self.sheet()
        labels = labels.copy()
        labels[:20] = 14
        atlas = self.atlas(np.s_[:3, :])
        atlas[32:44, 32:44] = (200, 150, 120)  # a patch of garment faces whose texels are skin
        report = figure_check.check_texture(positions, triangles, uv, atlas, labels, 1.7)
        assert report['measures']['skin_on_garment'] > 0.03
        assert [flag for flag in report['flags'] if flag['code'] == 'skin_on_garment']

    def test_single_skin_coloured_faces_scattered_over_a_garment_are_not_flagged(self):
        positions, triangles, uv, labels = self.sheet()
        labels = labels.copy()
        labels[:20] = 14
        atlas = self.atlas(np.s_[:3, :])
        for row in range(10, 60, 10):
            for column in range(6, 60, 12):
                atlas[row, column] = (200, 150, 120)  # a light fold of the cloth, one face wide
        report = figure_check.check_texture(positions, triangles, uv, atlas, labels, 1.7)
        assert report['measures']['skin_on_garment'] == 0.0

    def test_a_wide_skin_coloured_region_of_a_garment_label_is_not_flagged(self):
        positions, triangles, uv, labels = self.sheet()
        labels = labels.copy()
        labels[:20] = 14
        atlas = self.atlas(np.s_[:3, :])
        atlas[8:44, 8:44] = (
            200,
            150,
            120,
        )  # an apron of the same label as the shirt, the colour of skin, wider than a hand
        report = figure_check.check_texture(positions, triangles, uv, atlas, labels, 1.7)
        assert report['measures']['skin_on_garment'] == 0.0

    def test_a_garment_face_touching_skin_is_not_flagged_for_being_skin_coloured(self):
        positions, triangles, uv, labels = self.sheet()
        labels = labels.copy()
        labels[:20] = 14
        atlas = self.atlas(np.s_[:3, :])
        atlas[4:5, :] = (
            200,
            150,
            120,
        )  # the row of garment faces beside the skin: where a label boundary is a face out
        report = figure_check.check_texture(positions, triangles, uv, atlas, labels, 1.7)
        assert report['measures']['skin_on_garment'] == 0.0

    def test_a_figure_with_no_skin_faces_is_not_judged(self):
        positions, triangles, uv, labels = self.sheet()
        assert figure_check.check_texture(positions, triangles, uv, self.atlas(), labels, 1.7) == {
            'measures': {},
            'flags': [],
        }
