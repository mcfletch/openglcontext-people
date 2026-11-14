"""Tests for ``sleeves``: the arm chain, finding and measuring a sleeve, and the rebuild."""
import numpy as np
import pytest

import sleeves

CHAIN = [[0.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, -2.0, 0.0]]


def test_a_point_on_the_chain_is_on_its_legs_and_the_tangent_follows_them():
    point, tangent = sleeves.chain_point(CHAIN, 0.5)
    assert point == pytest.approx([0.0, -0.5, 0.0]) and tangent == pytest.approx([0.0, -1.0, 0.0])
    point, tangent = sleeves.chain_point(CHAIN, 1.0 + np.sqrt(2) / 2)
    assert point == pytest.approx([0.5, -1.5, 0.0], abs=1e-6) and tangent == pytest.approx([1 / np.sqrt(2), -1 / np.sqrt(2), 0.0], abs=1e-6)


def test_the_tangent_turns_gradually_at_a_joint_and_the_chain_continues_straight_past_its_ends():
    _, before = sleeves.chain_point(CHAIN, 1.0 - 0.05); _, at = sleeves.chain_point(CHAIN, 1.0); _, after = sleeves.chain_point(CHAIN, 1.0 + 0.05)
    assert before[0] < at[0] < after[0]
    point, _ = sleeves.chain_point(CHAIN, -0.5)
    assert point == pytest.approx([0.0, 0.5, 0.0])


def test_an_arms_radius_is_taken_from_the_vertices_beside_it():
    rng = np.random.default_rng(0); angle = rng.uniform(0, 2 * np.pi, 500); along = rng.uniform(0, 1.5, 500)
    arm = np.column_stack([0.04 * np.cos(angle), -along, 0.04 * np.sin(angle)])
    assert sleeves.arm_radius(arm, CHAIN, 0.5) == pytest.approx(0.04, abs=0.003)
    assert sleeves.arm_radius(arm + [0.5, 0.0, 0.0], CHAIN, 0.5) == 0.0


def tube_garment(radius=0.05, length=0.6, side=1):
    """A cylinder along +x (or -x) from x=0.2, open at both ends: (positions, triangles)."""
    stations, ring = 8, 12; v = []; f = []
    for i in range(stations):
        for j in range(ring):
            a = 2 * np.pi * j / ring; v.append([side * (0.2 + length * i / (stations - 1)), 0.1 + radius * np.cos(a), radius * np.sin(a)])
    for i in range(stations - 1):
        for j in range(ring):
            a, b, c, d = i * ring + j, i * ring + (j + 1) % ring, (i + 1) * ring + j, (i + 1) * ring + (j + 1) % ring; f += [(a, b, d), (a, d, c)]
    return np.array(v), np.array(f)


def two_tubes():
    left, left_f = tube_garment(side=1); right, right_f = tube_garment(side=-1)
    return np.concatenate([left, right]), np.concatenate([left_f, right_f + len(left)])


def box(half=0.2, tall=0.5, deep=0.12, cells=6):
    """The surface of a block, the width of a torso, as triangles: (positions, triangles)."""
    v, f = [], []
    def face(origin, u, w):
        base = len(v)
        for i in range(cells + 1):
            for j in range(cells + 1): v.append(origin + u * i / cells + w * j / cells)
        for i in range(cells):
            for j in range(cells):
                a = base + i * (cells + 1) + j; f.extend([(a, a + 1, a + cells + 2), (a, a + cells + 2, a + cells + 1)])
    x, y, z = np.array([2 * half, 0, 0]), np.array([0, 2 * tall, 0]), np.array([0, 0, 2 * deep]); o = np.array([-half, -tall, -deep])
    for origin, u, w in ((o, x, y), (o + z, x, y), (o, y, z), (o + x, y, z), (o, x, z), (o + y, x, z)): face(origin, u, w)
    return np.array(v), np.array(f)


def torso_with_sleeves():
    """Two tubes and a block between them: (positions, triangles, triangles in one tube)."""
    body, body_f = box(); P, F = two_tubes()
    return np.concatenate([P, body]), np.concatenate([F, body_f + len(P)]), len(F) // 2


def test_each_sleeve_is_found_on_its_own_side_and_leaves_the_torso_alone():
    P, F, per_tube = torso_with_sleeves()
    left, right = sleeves.find_sleeve(P, F, 1), sleeves.find_sleeve(P, F, -1)
    assert left[:per_tube].mean() > 0.9 and not left[per_tube:].any()
    assert right[per_tube:2 * per_tube].mean() > 0.9 and not right[:per_tube].any() and not right[2 * per_tube:].any()


def test_the_profile_of_a_sleeve_is_its_radius_and_length():
    P, F, _ = torso_with_sleeves()
    sleeve = sleeves.Sleeve(P, F, sleeves.find_sleeve(P, F, 1), 1)
    assert sleeve.stop - sleeve.start == pytest.approx(0.6, abs=0.06)
    assert sleeve.halves[2:-2].mean() == pytest.approx(0.05, abs=0.008)
    ring = np.array([sleeve.point(0.5, u) for u in np.linspace(0, 1, 9)[:-1]])
    assert np.ptp(np.linalg.norm(ring - ring.mean(0), axis=1)) < 0.01


def test_rebuilding_replaces_the_sleeves_and_keeps_the_atlas_square():
    from PIL import Image
    P, F, _ = torso_with_sleeves(); uv = np.random.default_rng(0).random((len(P), 2)); texture = Image.new('RGB', (64, 64), (200, 100, 50))
    new_P, new_F, new_uv, picture, profile = sleeves.rebuild(P, F, uv, texture)
    box_triangles = len(box()[1])
    assert picture.size == (64 + sleeves.STRIP, 64 + sleeves.STRIP) and set(profile) == {'1', '-1'}
    assert len(new_F) == box_triangles + 2 * 2 * sleeves.RING * (sleeves.STATIONS - 1) and new_uv.max() <= 1.0 and new_F.max() < len(new_P)


def test_what_lies_inside_a_tube_away_from_its_shoulder_end_is_dropped_and_the_rest_is_kept():
    size = 64 + sleeves.STRIP; P, F, _ = torso_with_sleeves(); uv = np.random.default_rng(0).random((len(P), 2)) * 0.5
    from PIL import Image
    new_P, new_F, new_uv, picture, _ = sleeves.rebuild(P, F, uv, Image.new('RGB', (64, 64)))
    axes = sleeves.tube_axes(new_P, new_uv, picture.size[0])
    centres, radius = axes[1]
    inside = (centres[4] + [0.0, 0.0, 0.0]); near_shoulder = centres[0]
    scrap = np.array([inside + [0, 0.01, 0], inside + [0.01, 0, 0.01], inside + [0, 0, 0.01]]); kept_scrap = np.array([near_shoulder + [0, 0.01, 0], near_shoulder + [0.01, 0, 0.01], near_shoulder + [0, 0, 0.01]])
    far = np.array([centres[4] + [0, 5 * radius, 0], centres[4] + [0.01, 5 * radius, 0], centres[4] + [0, 5 * radius, 0.01]])
    P2 = np.concatenate([new_P, scrap, kept_scrap, far]); base = len(new_P); T2 = np.concatenate([new_F, [[base, base + 1, base + 2], [base + 3, base + 4, base + 5], [base + 6, base + 7, base + 8]]])
    uv2 = np.concatenate([new_uv, np.zeros((9, 2))])
    result = sleeves.remove_leftovers(P2, T2, uv2, picture.size[0])
    assert len(result) == len(T2) - 2 and not any((t == [base, base + 1, base + 2]).all() for t in result)


def test_a_small_loose_piece_beside_a_tube_is_dropped_even_near_its_shoulder_end():
    from PIL import Image
    P, F, _ = torso_with_sleeves(); uv = np.random.default_rng(0).random((len(P), 2)) * 0.5
    new_P, new_F, new_uv, picture, _ = sleeves.rebuild(P, F, uv, Image.new('RGB', (64, 64)))
    centres, radius = sleeves.tube_axes(new_P, new_uv, picture.size[0])[1]
    scrap = np.array([centres[0] + [0, 1.5 * radius, 0], centres[0] + [0.01, 1.5 * radius, 0], centres[0] + [0, 1.5 * radius, 0.01]])
    base = len(new_P); P2 = np.concatenate([new_P, scrap]); T2 = np.concatenate([new_F, [[base, base + 1, base + 2]]]); uv2 = np.concatenate([new_uv, np.zeros((3, 2))])
    result = sleeves.remove_leftovers(P2, T2, uv2, picture.size[0])
    assert len(result) == len(T2) - 1


def test_a_flare_standing_off_the_body_beside_a_tube_is_dropped_and_one_far_from_it_is_kept():
    import fuse
    from PIL import Image
    from test_fuse import sphere
    P, F, _ = torso_with_sleeves(); uv = np.random.default_rng(0).random((len(P), 2)) * 0.5
    new_P, new_F, new_uv, picture, _ = sleeves.rebuild(P, F, uv, Image.new('RGB', (64, 64)))
    body = fuse.Surface(*sphere(0.2)); centres, radius = sleeves.tube_axes(new_P, new_uv, picture.size[0])[1]
    def shard(a): return np.array([a, a + [0.01, 0, 0], a + [0, 0.01, 0.0]])
    near, far = centres[5] + [0, 2.2 * radius, 0], centres[5] + [0, 8 * radius, 0]
    scraps = np.concatenate([shard(near), shard(near + [0.02, 0, 0.0]), shard(far), shard(far + [0.02, 0, 0.0])]); base = len(new_P)
    joined = [[base, base + 1, base + 2], [base + 1, base + 2, base + 4], [base + 6, base + 7, base + 8], [base + 7, base + 8, base + 10]]
    result = sleeves.remove_leftovers(np.concatenate([new_P, scraps]), np.concatenate([new_F, joined]), np.concatenate([new_uv, np.zeros((12, 2))]), picture.size[0], body=body, loose=2)
    kept = {tuple(t) for t in result}
    assert (base, base + 1, base + 2) not in kept and (base + 6, base + 7, base + 8) in kept


def test_what_a_cut_leaves_of_a_larger_piece_is_dropped_with_it():
    from PIL import Image
    P, F, _ = torso_with_sleeves(); uv = np.random.default_rng(0).random((len(P), 2)) * 0.5
    new_P, new_F, new_uv, picture, _ = sleeves.rebuild(P, F, uv, Image.new('RGB', (64, 64)))
    centres, radius = sleeves.tube_axes(new_P, new_uv, picture.size[0])[1]
    rows = [centres[4] + [0, k * radius, 0] for k in range(-3, 4)]                    # a ribbon across the tube: its middle is inside it
    ribbon = np.array([p + [dx, 0, 0] for p in rows for dx in (0.0, 0.01)]); base = len(new_P)
    quads = [[base + 2 * k, base + 2 * k + 1, base + 2 * k + 2, base + 2 * k + 3] for k in range(6)]
    joined = np.array([t for a, b, c, d in quads for t in ((a, b, c), (b, d, c))])
    result = sleeves.remove_leftovers(np.concatenate([new_P, ribbon]), np.concatenate([new_F, joined]), np.concatenate([new_uv, np.zeros((len(ribbon), 2))]), picture.size[0], loose=4)
    assert len(result) == len(new_F) and result.max() < base


def test_a_garment_with_a_sleeve_on_one_side_gets_one_tube():
    from PIL import Image
    P, F, per_tube = torso_with_sleeves(); F = np.concatenate([F[:per_tube], F[2 * per_tube:]]); uv = np.random.default_rng(0).random((len(P), 2)) * 0.5
    _, new_F, _, _, profile = sleeves.rebuild(P, F, uv, Image.new('RGB', (64, 64)))
    assert set(profile) == {'1'} and len(new_F) > 0


def test_a_sleeve_the_surface_skips_a_stretch_of_still_has_a_profile_all_along():
    P, F, per_tube = torso_with_sleeves(); centre = P[F[:per_tube]].mean(1)[:, 0]; lo, hi = np.percentile(centre, [30, 70])
    mask = np.zeros(len(F), bool); mask[:per_tube] = (centre < lo) | (centre > hi)
    sleeve = sleeves.Sleeve(P, F, mask, 1)
    assert np.isfinite(sleeve.halves).all() and np.isfinite(sleeve.centres).all()


def test_a_stub_on_a_torso_that_a_growth_would_run_down_is_not_a_sleeve():
    body, body_f = box(cells=10); stub, stub_f = tube_garment(length=0.05)
    assert not sleeves.find_sleeve(np.concatenate([body, stub]), np.concatenate([body_f, stub_f + len(body)]), 1).any()


def test_the_placer_serves_a_garment_with_a_sleeve_on_one_side():
    from PIL import Image
    P, F, per_tube = torso_with_sleeves(); F = np.concatenate([F[:per_tube], F[2 * per_tube:]]); uv = np.random.default_rng(0).random((len(P), 2)) * 0.5
    new_P, new_F, new_uv, picture, profile = sleeves.rebuild(P, F, uv, Image.new('RGB', (64, 64)))
    names = [side + bone for side in ('left', 'right') for bone in ('UpperArm', 'LowerArm', 'Hand')]
    heads = np.array([[s * x, 0.0, 0.0] for s in (1, -1) for x in (0.2, 0.5, 0.8)])
    arms = {'left': np.array([[0.5, 0.0, 0.0]]), 'right': np.array([[-0.5, 0.0, 0.0]])}
    placed = sleeves.placer(profile, picture.size[0])(new_P, new_uv, names, heads, arms, 1.0)
    assert np.isfinite(placed).all() and len(placed) == len(new_P)


def sleeved_garment():
    from PIL import Image
    P, F, _ = torso_with_sleeves()
    return P, F, np.random.default_rng(0).random((len(P), 2)) * 0.5, Image.new('RGB', (64, 64), (90, 90, 90))


def test_a_sleeve_the_photograph_shows_covering_part_of_the_arm_is_rebuilt_to_that_length_from_the_shoulder():
    P, F, uv, texture = sleeved_garment()
    _, _, _, _, profile = sleeves.rebuild(P, F, uv, texture, worn={1: 0.3, -1: 0.3}, scale=1.0)
    for side in ('1', '-1'):
        assert profile[side]['length'] == pytest.approx(0.3, abs=0.04) and profile[side]['anchored']


def test_a_sleeve_longer_than_the_photograph_shows_is_left_at_the_scans_length_and_unanchored():
    P, F, uv, texture = sleeved_garment()
    _, _, _, _, profile = sleeves.rebuild(P, F, uv, texture, worn={1: 5.0, -1: 5.0}, scale=1.0)
    assert profile['1']['length'] == pytest.approx(0.6, abs=0.06) and not profile['1']['anchored']


def test_an_arm_the_photograph_shows_bare_has_no_sleeve_and_the_scans_sleeve_is_removed():
    P, F, uv, texture = sleeved_garment()
    new_P, new_F, _, _, profile = sleeves.rebuild(P, F, uv, texture, worn={1: 0.0}, scale=1.0)
    assert set(profile) == {'-1'}
    assert (new_P[new_F][:, :, 0] > 0.25).sum() == 0


def test_an_anchored_sleeve_is_placed_from_the_shoulder_for_its_length():
    P, F, uv, texture = sleeved_garment()
    new_P, new_F, new_uv, picture, profile = sleeves.rebuild(P, F, uv, texture, worn={1: 0.3, -1: 0.3}, scale=1.0)
    names = [side + bone for side in ('left', 'right') for bone in ('UpperArm', 'LowerArm', 'Hand')]
    heads = np.array([[s * x, 0.0, 0.0] for s in (1, -1) for x in (0.2, 0.5, 0.8)])
    arms = {'left': np.array([[0.5, 0.0, 0.0]]), 'right': np.array([[-0.5, 0.0, 0.0]])}
    placed = sleeves.placer(profile, picture.size[0])(new_P, new_uv, names, heads, arms, 1.0)
    tube = placed[new_uv[:, 1] * picture.size[0] >= picture.size[0] - sleeves.STRIP]
    left = tube[tube[:, 0] > 0]
    assert left[:, 0].min() == pytest.approx(0.16, abs=0.02) and left[:, 0].max() == pytest.approx(0.46, abs=0.03)


def bodies_with_arms():
    """Body vertices for the torso_with_sleeves garment: the block's interior and an arm along each tube; (positions, {side: arm vertex indices})."""
    rng = np.random.default_rng(1)
    torso = rng.uniform([-0.15, -0.4, -0.08], [0.15, 0.4, 0.08], (400, 3))
    arms = {}
    points = [torso]
    for side in (1, -1):
        along = np.linspace(0.2, 0.8, 60); angle = rng.uniform(0, 2 * np.pi, 60)
        arm = np.stack([side * along, 0.1 + 0.03 * np.cos(angle), 0.03 * np.sin(angle)], 1)
        arms[side] = np.arange(sum(len(p) for p in points), sum(len(p) for p in points) + len(arm)); points.append(arm)
    return np.concatenate(points), arms


def test_the_cloth_lying_against_an_arm_of_the_fitted_body_is_that_sides_sleeve():
    P, F, per_tube = torso_with_sleeves(); body, arms = bodies_with_arms()
    masks = sleeves.arm_masks(P, F, 1.0, np.zeros(3), body, arms)
    assert set(masks) == {1, -1}
    centre = P[F].mean(1)[:, 0]
    assert masks[1][0].sum() >= 0.8 * per_tube and (centre[masks[1][0]] > 0.15).all()
    assert masks[-1][0].sum() >= 0.8 * per_tube and (centre[masks[-1][0]] < -0.15).all()
    assert masks[1][1] == pytest.approx([1.0, 0.0, 0.0], abs=0.15) and masks[-1][1] == pytest.approx([-1.0, 0.0, 0.0], abs=0.15)


def test_a_side_whose_arm_has_no_cloth_against_it_has_no_sleeve():
    P, F, per_tube = torso_with_sleeves(); body, arms = bodies_with_arms()
    F = np.concatenate([F[:per_tube], F[2 * per_tube:]])
    assert set(sleeves.arm_masks(P, F, 1.0, np.zeros(3), body, arms)) == {1}


def test_a_garment_with_no_long_sleeve_gets_the_one_the_arm_shows_when_the_finder_finds_none():
    from PIL import Image
    body, arms = bodies_with_arms(); box_P, box_F = box(); stub, stub_f = tube_garment(length=0.12, side=1)
    P = np.concatenate([box_P, stub]); F = np.concatenate([box_F, stub_f + len(box_P)]); uv = np.random.default_rng(0).random((len(P), 2)) * 0.5
    masks = sleeves.arm_masks(P, F, 1.0, np.zeros(3), body, arms)
    _, new_F, _, _, profile = sleeves.rebuild(P, F, uv, Image.new('RGB', (64, 64)), masks=masks)
    assert set(profile) == {'1'}


def test_cloth_against_the_arm_that_the_cuff_growth_missed_is_removed_with_the_sleeve(monkeypatch):
    from PIL import Image
    P, F, per_tube = torso_with_sleeves(); body, arms = bodies_with_arms(); uv = np.random.default_rng(0).random((len(P), 2)) * 0.5
    masks = sleeves.arm_masks(P, F, 1.0, np.zeros(3), body, arms)
    grown = sleeves.find_sleeve(P, F, 1)
    outer_half = grown & (P[F].mean(1)[:, 0] > 0.5)                 # the growth from the cuff stopped halfway along the sleeve
    real = sleeves.find_sleeve
    monkeypatch.setattr(sleeves, 'find_sleeve', lambda P_, F_, side: outer_half if side == 1 else real(P_, F_, side))
    new_P, new_F, new_uv, _, _ = sleeves.rebuild(P, F, uv, Image.new('RGB', (64, 64)), masks=masks)
    old = new_uv[new_F][:, :, 1].max(1) < 0.15                          # the garment's own triangles: the tubes' colour is in a strip below the picture
    assert (new_P[new_F[old]].mean(1)[:, 0] > 0.3).sum() == 0


def test_the_tube_vertices_of_a_side_are_those_in_its_half_of_the_strip_below_the_picture():
    from PIL import Image
    P, F, uv, texture = sleeved_garment()
    new_P, new_F, new_uv, picture, _ = sleeves.rebuild(P, F, uv, texture)
    size = picture.size[0]
    left = sleeves.tube_vertices(new_uv, size, 1); right = sleeves.tube_vertices(new_uv, size, -1)
    assert len(left) == len(right) == sleeves.STATIONS * (sleeves.RING + 1)
    assert (new_P[left][:, 0] > 0).all() and (new_P[right][:, 0] < 0).all()
    assert not set(left) & set(right)


def test_a_photograph_reading_is_ignored_where_the_sleeve_is_the_colour_of_skin():
    from PIL import Image
    P, F, uv, _ = sleeved_garment()
    skin = Image.new('RGB', (64, 64), (200, 150, 130))
    hand = [67.0, 17.0, 20.0]                                         # Lab of that colour, roughly
    _, _, _, _, profile = sleeves.rebuild(P, F, uv, skin, worn={1: 0.0, -1: 0.0}, scale=1.0, skin={1: hand, -1: hand})
    assert set(profile) == {'1', '-1'} and not profile['1']['anchored']


def test_a_photograph_reading_is_used_where_the_sleeve_is_not_the_colour_of_skin():
    from PIL import Image
    P, F, uv, _ = sleeved_garment()
    blue = Image.new('RGB', (64, 64), (40, 70, 140))
    hand = [67.0, 17.0, 20.0]
    _, _, _, _, profile = sleeves.rebuild(P, F, uv, blue, worn={1: 0.0, -1: 0.0}, scale=1.0, skin={1: hand, -1: hand})
    assert profile == {}


def test_an_arm_shown_bare_loses_the_root_of_the_scans_sleeve_at_the_shoulder_too(monkeypatch):
    from PIL import Image
    P, F, per_tube = torso_with_sleeves(); body, arms = bodies_with_arms(); uv = np.random.default_rng(0).random((len(P), 2)) * 0.5
    masks = sleeves.arm_masks(P, F, 1.0, np.zeros(3), body, arms)
    roots = sleeves.arm_masks(P, F, 1.0, np.zeros(3), body, arms, beyond=-1.0)
    assert roots[1][0].sum() > masks[1][0].sum()
    new_P, new_F, new_uv, _, profile = sleeves.rebuild(P, F, uv, Image.new('RGB', (64, 64), (90, 90, 90)), worn={1: 0.0}, scale=1.0, masks=masks, roots=roots)
    old = new_uv[new_F][:, :, 1].max(1) < 0.15
    left = new_P[new_F[old]].mean(1)[:, 0] > 0.21
    assert '1' not in profile and left.sum() == 0
