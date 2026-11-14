"""Tests for ``collide``: cloth pushed out of the body where the body would show through it."""

import collide
import numpy as np
import pytest


def cylinder(radius, sides, rings, top=1.0, bottom=0.0, centre=(0.0, 0.0)):
    """Points, triangles and outward normals of an open cylinder round the y axis through ``centre``."""
    angle = 2 * np.pi * np.arange(sides) / sides
    ys = np.linspace(bottom, top, rings)
    P = np.array(
        [[centre[0] + radius * np.cos(a), y, centre[1] + radius * np.sin(a)] for y in ys for a in angle]
    )
    N = np.array([[np.cos(a), 0.0, np.sin(a)] for y in ys for a in angle])
    T = []
    for i in range(rings - 1):
        for j in range(sides):
            a, b, c, d = (
                i * sides + j,
                i * sides + (j + 1) % sides,
                (i + 1) * sides + j,
                (i + 1) * sides + (j + 1) % sides,
            )
            T += [(a, b, d), (a, d, c)]
    return P, np.array(T), N


def test_cloth_inside_the_body_between_its_vertices_is_pushed_out_to_cover_it():
    body, _, normals = cylinder(0.10, 48, 12)
    cloth, triangles, _ = cylinder(
        0.10, 8, 4
    )  # an octagon through the body's surface: its faces lie 0.0076 m inside at their middles
    cloth = cloth * [0.93, 1, 0.93]  # and its corners inside the body by 0.7 cm
    moved = collide.clear_body(cloth, triangles, body, normals, np.zeros(len(body), int))
    radius = np.linalg.norm(moved[:, [0, 2]], axis=1)
    assert radius.min() > 0.10


def test_cloth_already_outside_the_body_is_left_alone():
    body, _, normals = cylinder(0.10, 48, 12)
    cloth, triangles, _ = cylinder(0.13, 16, 4)
    moved = collide.clear_body(cloth, triangles, body, normals, np.zeros(len(body), int))
    assert moved == pytest.approx(cloth, abs=1e-9)


def test_an_arm_beside_the_torso_does_not_push_the_torsos_cloth_out():
    torso_body, _, torso_normals = cylinder(0.10, 48, 12)
    arm_body, _, arm_normals = cylinder(0.04, 24, 12, centre=(0.13, 0.0))
    body = np.concatenate([torso_body, arm_body])
    normals = np.concatenate([torso_normals, arm_normals])
    groups = np.r_[np.zeros(len(torso_body), int), np.ones(len(arm_body), int)]
    cloth, triangles, _ = cylinder(0.105, 16, 4)
    moved = collide.clear_body(cloth, triangles, body, normals, groups)
    assert moved == pytest.approx(cloth, abs=1e-9)


def test_the_displacement_is_shared_by_the_vertices_a_seam_splits():
    body, _, normals = cylinder(0.10, 48, 12)
    cloth, triangles, _ = cylinder(0.09, 8, 4)
    seam = np.concatenate([cloth, cloth[:1]])  # a second copy of vertex 0 for the triangles of one face
    copy = len(cloth)
    triangles = triangles.copy()
    triangles[0, 0] = copy
    moved = collide.clear_body(seam, triangles, body, normals, np.zeros(len(body), int))
    assert moved[0] == pytest.approx(moved[copy])


def test_segment_groups_name_the_limb_a_bone_belongs_to():
    names = ['spine', 'leftUpperArm', 'rightUpperArm', 'leftHand', 'leftUpperLeg', 'head']
    bones = np.array([[0], [1], [2], [3], [4], [5]])
    weights = np.ones((6, 1))
    groups = collide.segment_groups(names, bones, weights)
    assert (
        groups[0] != groups[1] != groups[2]
        and groups[1] != groups[3]
        and len({groups[0], groups[4], groups[5]}) == 3
    )


def test_a_head_hand_or_foot_vertex_does_not_push_cloth_out():
    names = ['spine', 'head', 'leftHand', 'leftFoot']
    for bone in (1, 2, 3):
        body, _, normals = cylinder(0.10, 48, 12)
        groups = collide.segment_groups(names, np.full((len(body), 1), bone), np.ones((len(body), 1)))
        cloth, triangles, _ = cylinder(0.09, 8, 4)
        assert collide.clear_body(cloth, triangles, body, normals, groups) == pytest.approx(cloth, abs=1e-9)


def test_no_vertex_moves_further_than_the_limit_in_all():
    body, _, normals = cylinder(0.10, 48, 12)
    cloth, triangles, _ = cylinder(0.02, 8, 4)
    moved = collide.clear_body(cloth, triangles, body, normals, np.zeros(len(body), int), limit=0.05)
    assert np.linalg.norm(moved - cloth, axis=1).max() <= 0.05 + 1e-9
