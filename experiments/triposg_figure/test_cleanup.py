"""The ground cut, the visibility cull and the importance weights, on shapes whose right answer is known."""

import cleanup
import numpy as np
import pytest
import trimesh


def _mesh(m: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(m.vertices, float), np.asarray(m.faces, int)


def _upright(m: trimesh.Trimesh) -> trimesh.Trimesh:
    """``m`` turned so what trimesh built along z stands along y."""
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, (1, 0, 0)))
    return m


def _open_edges(faces: np.ndarray) -> int:
    both = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, counts = np.unique(np.sort(both, axis=1), axis=0, return_counts=True)
    return int((counts == 1).sum())


def _standing_on_a_slab(slab: bool) -> tuple[np.ndarray, np.ndarray]:
    """A column 1 m tall and 0.2 m across, with its foot sunk in a 0.8 m square sheet 3 cm thick."""
    column = _upright(trimesh.creation.cylinder(radius=0.1, height=0.98, sections=32))
    column.apply_translation((0, 0.02 + 0.49, 0))
    column = column.subdivide_to_size(0.03)
    parts = [column]
    if slab:
        sheet = trimesh.creation.box(extents=(0.8, 0.03, 0.8))
        sheet.apply_translation((0, 0.015, 0))
        parts.append(sheet.subdivide_to_size(0.03))
    return _mesh(trimesh.util.concatenate(parts))


class TestGround:
    def test_a_figure_on_nothing_wider_than_itself_has_no_ground(self):
        positions, faces = _standing_on_a_slab(slab=False)
        assert cleanup.find_ground(positions, faces) is None

    def test_the_sheet_under_the_foot_is_found_above_its_top(self):
        positions, faces = _standing_on_a_slab(slab=True)
        cut = cleanup.find_ground(positions, faces)
        assert cut is not None
        assert 0.03 <= cut < 0.06

    def test_the_sheet_is_cut_away_and_the_foot_closed(self):
        positions, faces = _standing_on_a_slab(slab=True)
        kept, triangles = cleanup.remove_ground(positions, faces)
        assert np.ptp(kept[:, 0]) < 0.25
        assert kept[:, 1].min() >= 0.03
        assert _open_edges(triangles) == 0

    def test_the_cap_faces_down(self):
        positions, faces = _standing_on_a_slab(slab=True)
        kept, triangles = cleanup.remove_ground(positions, faces)
        corners = kept[triangles]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        floor = np.abs(corners[..., 1] - kept[:, 1].min()).max(axis=1) < 1e-6
        assert floor.sum() > 10
        assert (normals[floor, 1] < 0).all()

    def test_a_mesh_without_ground_is_returned_unchanged(self):
        positions, faces = _standing_on_a_slab(slab=False)
        kept, triangles = cleanup.remove_ground(positions, faces)
        assert kept is positions and triangles is faces


class TestVisibility:
    def test_the_wall_inside_a_shell_is_not_seen(self):
        outer = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        inner = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
        positions, faces = _mesh(trimesh.util.concatenate([outer, inner]))
        seen = cleanup.visible_faces(positions, faces, voxel=0.03)
        outside = np.arange(len(faces)) < len(outer.faces)
        upper = positions[faces].mean(axis=1)[:, 1] > 0.0
        assert seen[outside & upper].all()
        assert not seen[~outside].any()

    def test_protected_vertices_keep_their_faces_however_hidden(self):
        outer = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        inner = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
        positions, faces = _mesh(trimesh.util.concatenate([outer, inner]))
        protect = np.linalg.norm(positions, axis=1) < 0.6
        seen = cleanup.visible_faces(positions, faces, voxel=0.03, protect=protect)
        assert seen[len(outer.faces) :].all()

    def test_the_hands_feet_and_head_of_a_figure_are_protected(self):
        positions, faces = _cross()
        positions = positions[:, [0, 2, 1]]  # stand the sheet up: the body is 1 m tall, the arms at half height
        keep = cleanup.protected(positions, faces)
        assert keep[positions[:, 0] > 1.7].all()
        assert not keep[(positions[:, 0] > 0.1) & (positions[:, 0] < 0.9) & (positions[:, 1] < 0.8)].any()

    def test_a_lone_surface_is_all_seen_from_the_side(self):
        ball = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        positions, faces = _mesh(ball)
        seen = cleanup.visible_faces(positions, faces, voxel=0.03)
        around = np.abs(positions[faces].mean(axis=1)[:, 1]) < 0.7
        assert seen[around].all()

    def test_compact_drops_the_vertices_nothing_uses(self):
        positions = np.arange(12, dtype=float).reshape(4, 3)
        kept, faces = cleanup.compact(positions, np.array([[1, 2, 3]]))
        assert len(kept) == 3
        assert (kept[faces] == positions[[1, 2, 3]]).all()


def _cross(spacing: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """A flat sheet: a 1 m square body with a 0.1 m wide, 0.8 m long arm out of each side, evenly triangulated."""
    nx, ny = int(round(2.6 / spacing)), int(round(1.0 / spacing))
    x0 = -0.8
    cell = np.zeros((nx, ny), bool)
    xs = x0 + (np.arange(nx) + 0.5) * spacing
    ys = (np.arange(ny) + 0.5) * spacing
    gx, gy = np.meshgrid(xs, ys, indexing='ij')
    body = (gx > 0.0) & (gx < 1.0)
    arm = (np.abs(gy - 0.5) < 0.05)
    cell[:] = body | arm
    index = -np.ones((nx + 1, ny + 1), int)
    corners = np.zeros((nx + 1, ny + 1), bool)
    for dx in (0, 1):
        for dy in (0, 1):
            corners[dx : nx + dx, dy : ny + dy] |= cell
    index[corners] = np.arange(int(corners.sum()))
    positions = np.zeros((int(corners.sum()), 3))
    ix, iy = np.nonzero(corners)
    positions[:, 0], positions[:, 2] = x0 + ix * spacing, iy * spacing
    cx, cy = np.nonzero(cell)
    a, b, c, d = index[cx, cy], index[cx + 1, cy], index[cx + 1, cy + 1], index[cx, cy + 1]
    return positions, np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


class TestLimbs:
    def test_the_end_of_an_arm_is_a_limb_end_and_the_body_is_not(self):
        positions, faces = _cross()
        ends = cleanup.limb_ends(positions, faces)
        used = np.unique(faces)
        for side in (-1, 1):
            tip = (positions[:, 0] > 1.65) if side > 0 else (positions[:, 0] < -0.65)
            assert ends[tip].all()
        assert not ends[(positions[:, 0] > 0.05) & (positions[:, 0] < 0.95)].any()
        assert used.size > 0

    def test_the_root_of_an_arm_is_not_an_end(self):
        positions, faces = _cross()
        ends = cleanup.limb_ends(positions, faces)
        assert not ends[(positions[:, 0] > 1.0) & (positions[:, 0] < 1.3)].any()

    def test_an_arm_is_an_end_only_as_far_as_its_reach(self):
        positions, faces = _cross()
        ends = cleanup.limb_ends(positions, faces, reach=0.2)
        reach = positions[ends][:, 0]
        assert reach[reach > 1.0].min() > 1.8 - 0.2 - 0.05

    def test_a_short_stub_is_not_a_limb(self):
        positions, faces = _cross()
        keep = positions[:, 0] < 1.15  # the right arm cut to 15 cm
        stub = np.all(keep[faces], axis=1)
        compacted, triangles = cleanup.compact(positions, faces[stub])
        assert not cleanup.limb_ends(compacted, triangles)[compacted[:, 0] > 1.0].any()

    def test_a_ball_has_no_limbs(self):
        ball = trimesh.creation.icosphere(subdivisions=4, radius=0.4)
        positions, faces = _mesh(ball)
        assert not cleanup.limb_ends(positions, faces).any()


class TestImportance:
    def test_the_head_outweighs_the_body_below_it(self):
        body = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
        body.vertices = body.vertices * (0.3, 1.0, 0.3)
        positions, faces = _mesh(body)
        weight = cleanup.importance(positions, faces)
        share = (positions[:, 1] - positions[:, 1].min()) / np.ptp(positions[:, 1])
        assert weight[share > 0.9].min() >= 3.0
        assert weight[(share > 0.3) & (share < 0.8)].max() <= 1.0

    @pytest.mark.parametrize('skirt', [True, False])
    def test_a_wide_single_lower_body_is_a_skirt(self, skirt):
        if skirt:
            lower = _upright(trimesh.creation.cone(radius=0.5, height=0.9, sections=48))
            lower.vertices = lower.vertices * (1, -1, 1) + (0, 0.9, 0)  # wide at the bottom
            lower.invert()  # the reflection turned it inside out
            lower = lower.subdivide_to_size(0.03)
        else:
            legs = []
            for x in (-0.15, 0.15):
                leg = _upright(trimesh.creation.cylinder(radius=0.06, height=0.9, sections=24))
                leg.apply_translation((x, 0.45, 0))
                legs.append(leg.subdivide_to_size(0.03))
            lower = trimesh.util.concatenate(legs)
        torso = _upright(trimesh.creation.cylinder(radius=0.12, height=1.0, sections=24))
        torso.apply_translation((0, 1.4, 0))
        positions, faces = _mesh(trimesh.util.concatenate([lower, torso.subdivide_to_size(0.03)]))
        weight = cleanup.importance(positions, faces)
        share = (positions[:, 1] - positions[:, 1].min()) / np.ptp(positions[:, 1])
        middle = (share > 0.1) & (share < 0.4)
        assert np.isclose(weight[middle].mean(), 0.2 if skirt else 0.6, atol=0.05)
