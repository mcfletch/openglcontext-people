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
    """A column 1 m tall and 0.2 m across, with its foot sunk in a 0.8 m square sheet 1.5 cm thick."""
    column = _upright(trimesh.creation.cylinder(radius=0.1, height=0.99, sections=32))
    column.apply_translation((0, 0.01 + 0.495, 0))
    column = column.subdivide_to_size(0.03)
    parts = [column]
    if slab:
        sheet = trimesh.creation.box(extents=(0.8, 0.015, 0.8))
        sheet.apply_translation((0, 0.0075, 0))
        parts.append(sheet.subdivide_to_size(0.03))
    return _mesh(trimesh.util.concatenate(parts))


class TestGround:
    def test_a_figure_on_nothing_wider_than_itself_has_no_ground(self):
        positions, faces = _standing_on_a_slab(slab=False)
        assert cleanup.find_ground(positions, faces) is None

    def test_a_boot_with_a_long_sole_is_not_ground(self):
        """The sole runs forward of the shaft only, so it is wider than the shaft above it on one side."""
        sole = trimesh.creation.box(extents=(0.12, 0.03, 0.34)).subdivide_to_size(0.02)
        sole.apply_translation((0.0, 0.015, 0.07))
        shaft = _upright(trimesh.creation.cylinder(radius=0.06, height=0.9, sections=32)).subdivide_to_size(
            0.02
        )
        shaft.apply_translation((0.0, 0.03 + 0.45, 0.0))
        positions, faces = _mesh(trimesh.util.concatenate([sole, shaft]))
        assert cleanup.find_ground(positions, faces) is None

    def test_a_tall_boot_wider_than_its_shaft_on_every_side_is_not_ground(self):
        boot = trimesh.creation.box(extents=(0.2, 0.055, 0.3)).subdivide_to_size(
            0.02
        )  # 5.5 cm of toe box and sole
        boot.apply_translation((0.0, 0.0275, 0.06))
        shaft = _upright(trimesh.creation.cylinder(radius=0.05, height=0.9, sections=32)).subdivide_to_size(
            0.02
        )
        shaft.apply_translation((0.0, 0.055 + 0.45, 0.0))
        positions, faces = _mesh(trimesh.util.concatenate([boot, shaft]))
        assert cleanup.find_ground(positions, faces) is None

    def test_the_sheet_under_the_foot_is_found_above_its_top(self):
        positions, faces = _standing_on_a_slab(slab=True)
        cut = cleanup.find_ground(positions, faces)
        assert cut is not None
        assert 0.015 <= cut < 0.04

    def test_the_sheet_is_cut_away_and_the_foot_closed(self):
        positions, faces = _standing_on_a_slab(slab=True)
        kept, triangles = cleanup.remove_ground(positions, faces)
        assert np.ptp(kept[:, 0]) < 0.25
        assert kept[:, 1].min() >= 0.015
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

    def test_a_small_hidden_patch_is_kept_and_a_large_one_is_not(self):
        outer = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        large = trimesh.creation.icosphere(subdivisions=2, radius=0.5)  # area 3.1
        small = trimesh.creation.icosphere(subdivisions=1, radius=0.05)  # area 0.03
        small.apply_translation((0.0, 0.0, -0.6))
        positions, faces = _mesh(trimesh.util.concatenate([outer, large, small]))
        seen = cleanup.visible_faces(positions, faces, voxel=0.03, patch=0.1)
        first_large, first_small = len(outer.faces), len(outer.faces) + len(large.faces)
        assert not seen[first_large:first_small].any()
        assert seen[first_small:].all()

    @pytest.mark.parametrize(('columns', 'restored'), [(6, True), (50, False)])
    def test_a_hidden_strip_beside_seen_surface_is_put_back_only_when_narrow(self, columns, restored):
        positions, faces = _sheet(rows=40, columns=100)
        centre = positions[faces].mean(axis=1)[:, 0]
        seen = np.abs(centre - 0.5) > columns * 0.005  # a strip of that many columns is hidden
        mended = cleanup._restore_small_patches(positions, faces, seen, patch=0.001, thin=0.08)
        assert mended.all() == restored

    def test_a_wide_hidden_region_with_a_ragged_border_is_still_removed(self):
        """A ragged border is long, which made a region's area look small beside it."""
        outer = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        inner = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
        rng = np.random.default_rng(5)
        low = inner.triangles_center[:, 1] < -0.1
        keep = ~(low & (rng.random(len(inner.faces)) < 0.5))  # a bowl with a torn rim
        positions = np.vstack([np.asarray(outer.vertices), np.asarray(inner.vertices)])
        faces = np.vstack([np.asarray(outer.faces), np.asarray(inner.faces)[keep] + len(outer.vertices)])
        seen = cleanup.visible_faces(positions, faces, voxel=0.03)
        corners = positions[faces[len(outer.faces) :]]
        area = 0.5 * np.linalg.norm(
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
        )
        assert (
            area[seen[len(outer.faces) :]].sum() < 0.3 * area.sum()
        )  # torn-off scraps under the patch size come back

    def test_a_crevice_mouth_is_kept_when_the_hidden_mass_behind_it_is_large(self):
        positions, faces = _sheet(rows=40, columns=100)
        column = positions[faces].mean(axis=1)[:, 0] / 0.01
        seen = column >= 50  # the left half of the sheet is hidden: 50 cm of it
        mended = cleanup._restore_small_patches(positions, faces, seen, patch=0.001, thin=0.08, crevice=0.04)
        assert mended[(column > 46) & (column < 50)].all()  # within 4 cm of the visible half
        assert not mended[column < 30].any()  # deep inside

    def test_protected_vertices_keep_their_faces_however_hidden(self):
        outer = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        inner = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
        positions, faces = _mesh(trimesh.util.concatenate([outer, inner]))
        protect = np.linalg.norm(positions, axis=1) < 0.6
        seen = cleanup.visible_faces(positions, faces, voxel=0.03, protect=protect)
        assert seen[len(outer.faces) :].all()

    def test_the_hands_feet_and_head_of_a_figure_are_protected(self):
        positions, faces = _cross()
        positions = positions[
            :, [0, 2, 1]
        ]  # stand the sheet up: the body is 1 m tall, the arms at half height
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
    arm = np.abs(gy - 0.5) < 0.05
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


def _sheet(
    rows: int = 40, columns: int = 60, spacing: float = 0.01, cut=None
) -> tuple[np.ndarray, np.ndarray]:
    """A flat sheet in the xz plane, facing +y, of ``rows`` by ``columns`` cells, without the cells ``cut(row, column)`` names."""
    index = np.arange((rows + 1) * (columns + 1)).reshape(rows + 1, columns + 1)
    gz, gx = np.meshgrid(np.arange(rows + 1), np.arange(columns + 1), indexing='ij')
    positions = np.stack([gx * spacing, np.zeros_like(gx, float), gz * spacing], axis=-1).reshape(-1, 3)
    triangles = []
    for r in range(rows):
        for c in range(columns):
            if cut is not None and cut(r, c):
                continue
            a, b, d, e = index[r, c], index[r, c + 1], index[r + 1, c], index[r + 1, c + 1]
            triangles += [(a, d, b), (b, d, e)]
    return positions, np.array(triangles)


def _border_length(positions: np.ndarray, faces: np.ndarray) -> float:
    both = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    unique, counts = np.unique(np.sort(both, axis=1), axis=0, return_counts=True)
    edge = unique[counts == 1]
    return float(np.linalg.norm(positions[edge[:, 0]] - positions[edge[:, 1]], axis=1).sum())


class TestZip:
    def test_a_narrow_slit_inside_a_sheet_is_closed(self):
        positions, faces = _sheet(cut=lambda r, c: 10 <= r < 30 and c == 30)  # 1 cm wide, 20 cm long
        outline = 2 * (0.6 + 0.4)
        assert _border_length(positions, faces) > outline + 0.3
        positions, zipped = cleanup.zip_gaps(positions, faces, reach=0.03)
        assert abs(_border_length(positions, zipped) - outline) < 1e-6

    def test_a_notch_open_to_the_edge_is_closed(self):
        positions, faces = _sheet(cut=lambda r, c: r < 25 and c == 30)  # a 1 cm cut from the edge
        positions, zipped = cleanup.zip_gaps(positions, faces, reach=0.03)
        assert _border_length(positions, zipped) < 2 * (0.6 + 0.4) + 0.05

    def test_a_gap_wider_than_the_reach_is_left_alone(self):
        positions, faces = _sheet(cut=lambda r, c: 10 <= r < 30 and 28 <= c < 33)  # 5 cm wide
        positions, zipped = cleanup.zip_gaps(positions, faces, reach=0.03)
        assert _border_length(positions, zipped) > 2 * (0.6 + 0.4) + 0.3

    def test_the_new_faces_face_the_way_the_sheet_does(self):
        positions, faces = _sheet(cut=lambda r, c: 10 <= r < 30 and c == 30)
        positions, zipped = cleanup.zip_gaps(positions, faces, reach=0.03)
        corners = positions[zipped]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        assert (normals[:, 1] > 0).all()
        assert len(zipped) > len(faces)

    def test_no_edge_gains_a_third_face(self):
        positions, faces = _sheet(cut=lambda r, c: 10 <= r < 30 and c == 30)
        positions, zipped = cleanup.zip_gaps(positions, faces, reach=0.03)
        both = np.concatenate([zipped[:, [0, 1]], zipped[:, [1, 2]], zipped[:, [2, 0]]])
        _, counts = np.unique(np.sort(both, axis=1), axis=0, return_counts=True)
        assert counts.max() <= 2


class TestPinches:
    def test_a_vertex_where_two_strands_touch_becomes_two(self):
        positions = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, -1]], float)
        faces = np.array([[0, 2, 1], [0, 3, 4]])  # two triangles meeting at vertex 0 only
        split, new = cleanup.split_pinches(positions, faces)
        assert len(split) == len(positions) + 1
        assert len(set(new[0]) & set(new[1])) == 0

    def test_a_vertex_inside_a_sheet_stays_one(self):
        positions, faces = _sheet(rows=4, columns=4)
        split, new = cleanup.split_pinches(positions, faces)
        assert len(np.unique(new)) == len(np.unique(faces))

    def test_a_loop_through_a_pinch_is_found_only_after_splitting(self):
        """Two squares touching at one corner: the open edge round them passes through the pinch twice."""
        positions = np.array(
            [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1], [-1, 0, 0], [-1, 0, -1], [0, 0, -1]], float
        )
        faces = np.array([[0, 3, 1], [1, 3, 2], [0, 6, 4], [4, 6, 5]])
        assert len(cleanup._boundary_loops(faces)) == 1  # the pinch loses one
        split, new = cleanup.split_pinches(positions, faces)
        assert len(cleanup._boundary_loops(new)) == 2


def _skirt(
    radius: float = 0.3, height: float = 0.6, spacing: float = 0.01, ragged: float = 0.04, seed: int = 3
):
    """An open tube standing on y = 0 with strands of up to ``ragged`` m hanging or missing along its lower edge."""
    around = int(round(2 * np.pi * radius / spacing))
    rows = int(round(height / spacing))
    rng = np.random.default_rng(seed)
    cut = np.round(rng.uniform(-ragged, ragged, around) / spacing).astype(
        int
    )  # cells removed (+) or added (-)
    angle = 2 * np.pi * np.arange(around) / around
    index = np.arange((rows + 1) * around).reshape(rows + 1, around)
    positions = np.stack(
        [
            np.tile(radius * np.cos(angle), rows + 1),
            np.repeat(height - np.arange(rows + 1) * spacing, around),
            np.tile(radius * np.sin(angle), rows + 1),
        ],
        axis=1,
    )
    triangles = []
    for r in range(rows):
        for c in range(around):
            if r >= rows - max(cut[c], 0):  # the bottom of this column is missing
                continue
            d = (c + 1) % around
            a, b, e, f = index[r, c], index[r, d], index[r + 1, c], index[r + 1, d]
            triangles += [(a, e, b), (b, e, f)]
    return positions, np.array(triangles)


def _roughness(heights: np.ndarray) -> float:
    """The mean height change between neighbouring vertices of a closed loop."""
    return float(np.abs(np.diff(np.append(heights, heights[0]))).mean())


class TestHem:
    def test_the_edge_of_a_ragged_hem_is_made_level(self):
        positions, faces = _skirt()
        positions, faces = cleanup.split_pinches(positions, faces)
        before = cleanup._boundary_loops(faces)
        low = min(before, key=lambda loop: positions[loop][:, 1].mean())  # the lower edge, not the waist
        heights = positions[low][:, 1]
        trimmed, kept = cleanup.trim_hem(positions, faces)
        loops = cleanup._boundary_loops(kept)
        hem = trimmed[min(loops, key=lambda loop: trimmed[loop][:, 1].mean())][:, 1]
        assert hem.std() < 0.6 * heights.std()
        assert _roughness(hem) < 0.3 * _roughness(heights)
        assert abs(np.median(hem) - np.median(heights)) < 0.03

    def test_nothing_above_the_ragged_zone_moves(self):
        positions, faces = _skirt()
        trimmed, kept = cleanup.trim_hem(positions, faces)
        used = np.unique(kept)
        high = trimmed[used][:, 1] > 0.15
        original = {tuple(np.round(p, 6)) for p in positions[positions[:, 1] > 0.15]}
        assert {tuple(np.round(p, 6)) for p in trimmed[used][high]} <= original

    def test_a_separate_piece_below_the_hem_is_left_alone_wherever_it_is(self):
        positions, faces = _skirt()
        foot = trimesh.creation.box(extents=(0.08, 0.05, 0.2))
        foot.apply_translation((0.22, -0.02, 0.0))  # under the hem, nearly at the skirt's own radius
        everything = np.vstack([positions, np.asarray(foot.vertices)])
        trimmed, kept = cleanup.trim_hem(
            everything, np.vstack([faces, np.asarray(foot.faces) + len(positions)])
        )
        present = {tuple(np.round(p, 6)) for p in trimmed[np.unique(kept)]}
        assert {tuple(np.round(p, 6)) for p in np.asarray(foot.vertices)} <= present

    def test_a_foot_joined_to_the_skirt_far_above_the_hem_is_left_alone(self):
        positions, faces = _skirt()
        foot = trimesh.creation.box(extents=(0.08, 0.05, 0.2))
        foot.apply_translation((0.22, -0.02, 0.0))
        foot_vertices = np.asarray(foot.vertices)
        everything = np.vstack([positions, foot_vertices])
        top_rim = int(
            np.argmax(positions[:, 1] - 10 * np.abs(positions[:, 0] - 0.3))
        )  # a vertex at the waist
        bridge = np.array([[top_rim, len(positions), len(positions) + 1]])  # one sliver joins the two pieces
        joined = np.vstack([faces, np.asarray(foot.faces) + len(positions), bridge])
        trimmed, kept = cleanup.trim_hem(everything, joined)
        present = {tuple(np.round(p, 6)) for p in trimmed[np.unique(kept)]}
        assert {tuple(np.round(p, 6)) for p in foot_vertices} <= present

    def test_the_hem_of_an_open_garment_is_left_alone(self):
        """A cloak's hem is an arc: it has no height at the angles where the cloak is open, so it is not levelled."""
        positions, faces = _skirt()
        angle = np.arctan2(positions[faces].mean(axis=1)[:, 2], positions[faces].mean(axis=1)[:, 0])
        open_cloak = faces[angle < 0.0]  # the half of the tube on one side
        trimmed, kept = cleanup.trim_hem(positions, open_cloak)
        assert len(kept) == len(open_cloak)

    def test_a_hem_with_widely_spaced_vertices_is_levelled_over_the_same_arc(self):
        positions, faces = _skirt(spacing=0.03, ragged=0.06, radius=0.5, height=0.9, seed=4)
        positions, faces = cleanup.split_pinches(positions, faces)
        low = min(cleanup._boundary_loops(faces), key=lambda loop: positions[loop][:, 1].mean())
        trimmed, kept = cleanup.trim_hem(positions, faces)
        hem = trimmed[min(cleanup._boundary_loops(kept), key=lambda loop: trimmed[loop][:, 1].mean())][:, 1]
        assert _roughness(hem) < 0.6 * _roughness(positions[low][:, 1])

    def test_the_top_of_a_deep_narrow_notch_is_not_dragged_down_to_the_hem(self):
        positions, faces = _skirt(ragged=0.0)  # a straight hem
        around = int(round(2 * np.pi * 0.3 / 0.01))
        columns = np.round(
            np.arctan2(positions[faces].mean(axis=1)[:, 2], positions[faces].mean(axis=1)[:, 0])
            / (2 * np.pi)
            * around
        ).astype(int)
        notch = (columns % around == 5) & (
            positions[faces].mean(axis=1)[:, 1] < 0.35
        )  # 25 cm up from the hem, one cell wide
        top = positions[faces[~notch]][:, :, 1]
        trimmed, kept = cleanup.trim_hem(positions, faces[~notch])
        edge = trimmed[np.unique(kept)]
        assert edge[:, 1].max() > 0.5  # nothing was lowered through the body of the skirt
        assert top.max() <= 0.6 + 1e-9

    def test_a_mesh_with_no_hem_is_returned_unchanged(self):
        ball = trimesh.creation.icosphere(subdivisions=3)
        positions, faces = _mesh(ball)
        trimmed, kept = cleanup.trim_hem(positions, faces)
        assert len(kept) == len(faces)
