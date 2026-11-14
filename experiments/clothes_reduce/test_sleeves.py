"""Tests for ``sleeves``: the arm chain, the profile measured from a tube, and the placed rings."""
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
    """A closed-ended cylinder along +x (or -x) from x=0.2: the garment's x > 0.17 region holds only it."""
    stations, ring = 8, 12; v = []; f = []
    for i in range(stations):
        for j in range(ring):
            a = 2 * np.pi * j / ring; v.append([side * (0.2 + length * i / (stations - 1)), 0.1 + radius * np.cos(a), radius * np.sin(a)])
    for i in range(stations - 1):
        for j in range(ring):
            a, b, c, d = i * ring + j, i * ring + (j + 1) % ring, (i + 1) * ring + j, (i + 1) * ring + (j + 1) % ring; f += [(a, b, d), (a, d, c)]
    return np.array(v), np.array(f)


def test_the_profile_of_a_tube_is_its_radius_and_length():
    P, F = tube_garment(radius=0.05, length=0.6)
    sleeve = sleeves.Sleeve(P, F, sleeves.find_sleeve(P, F, 1), 1)
    assert sleeve.stop - sleeve.start == pytest.approx(0.6, abs=0.02)
    assert sleeve.halves[2:-2].mean() == pytest.approx(0.05, abs=0.006)
    ring = np.array([sleeve.point(0.5, u) for u in np.linspace(0, 1, 9)[:-1]])
    assert np.ptp(np.linalg.norm(ring - ring.mean(0), axis=1)) < 0.01


def test_the_sleeve_is_found_on_its_own_side_only():
    P, F = tube_garment(side=-1)
    assert not sleeves.find_sleeve(P, F, 1).any() and sleeves.find_sleeve(P, F, -1).all()


def test_rebuilding_replaces_the_sleeves_and_keeps_the_atlas_square():
    from PIL import Image
    P, F = tube_garment(side=1); P2, F2 = tube_garment(side=-1); P = np.concatenate([P, P2]); F = np.concatenate([F, F2 + len(P2)])
    uv = np.random.default_rng(0).random((len(P), 2)); texture = Image.new('RGB', (64, 64), (200, 100, 50))
    new_P, new_F, new_uv, picture, profile = sleeves.rebuild(P, F, uv, texture)
    assert picture.size == (64 + sleeves.STRIP, 64 + sleeves.STRIP) and set(profile) == {'1', '-1'}
    assert len(new_F) == 2 * 2 * sleeves.RING * (sleeves.STATIONS - 1) and new_uv.max() <= 1.0 and new_F.max() < len(new_P)
