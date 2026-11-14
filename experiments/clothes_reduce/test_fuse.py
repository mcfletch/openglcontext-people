"""Tests for ``fuse``: body surface queries, winding by piece and the body triangles a garment covers."""
import numpy as np
import pytest

import fuse


def sphere(radius, rings=24, sectors=32):
    """A closed sphere wound outward: (positions, triangles)."""
    v = [(0.0, radius, 0.0)]
    for i in range(1, rings):
        a = np.pi * i / rings
        v += [(radius * np.sin(a) * np.cos(b), radius * np.cos(a), radius * np.sin(a) * np.sin(b)) for b in np.linspace(0, 2 * np.pi, sectors, endpoint=False)]
    v.append((0.0, -radius, 0.0)); t = []
    for s in range(sectors):
        t.append((0, 1 + (s + 1) % sectors, 1 + s))
    for i in range(rings - 2):
        for s in range(sectors):
            a, b = 1 + i * sectors + s, 1 + i * sectors + (s + 1) % sectors
            t += [(a, b, a + sectors), (b, b + sectors, a + sectors)]
    last = len(v) - 1
    for s in range(sectors):
        t.append((last, 1 + (rings - 2) * sectors + s, 1 + (rings - 2) * sectors + (s + 1) % sectors))
    return np.array(v), np.array(t)


@pytest.fixture
def body():
    return fuse.Surface(*sphere(1.0))


def outward(positions, triangles, centre=np.zeros(3)):
    c = positions[triangles]; n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]); return ((n * (c.mean(1) - centre)).sum(1) > 0).mean()


def test_the_test_sphere_is_wound_outward():
    p, t = sphere(1.0)
    assert outward(p, t) > 0.99


def test_signed_distance_is_positive_outside_and_negative_inside(body):
    d, touch = body.signed(np.array([[1.3, 0, 0], [0.6, 0, 0], [0, 1.1, 0]]))
    assert d[0] == pytest.approx(0.3, abs=0.02) and d[1] == pytest.approx(-0.4, abs=0.02) and d[2] == pytest.approx(0.1, abs=0.02)
    assert np.linalg.norm(touch[0]) == pytest.approx(1.0, abs=0.01)


def test_a_piece_wound_inward_is_turned_whole_and_one_wound_outward_is_left():
    p, t = sphere(1.2)
    far = fuse.Surface(*sphere(1.0))
    fixed, turned = fuse.orient_pieces(p, t, far)
    assert turned == 0 and (fixed == t).all()
    inward = t[:, [0, 2, 1]]
    fixed, turned = fuse.orient_pieces(p, inward, far)
    assert turned == len(t) and outward(p, fixed) > 0.99


def test_pieces_join_triangles_that_share_a_position_even_when_their_vertices_are_separate():
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [9, 9, 9], [10, 9, 9], [9, 10, 9]], float)
    t = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    label = fuse.pieces(p, t)
    assert label[0] == label[1] and label[2] != label[0]


def test_skin_under_a_shell_is_covered_and_skin_beyond_its_rim_is_not(body):
    p, t = sphere(1.05)
    keep = p[t].mean(1)[:, 1] > 0.0          # the upper half of a slightly larger sphere: a cap
    cap = fuse.Surface(p, t[keep])
    hidden = fuse.covered_by(body, cap)
    centres = body.positions[body.triangles].mean(1)
    assert hidden[centres[:, 1] > 0.3].mean() > 0.9
    assert not hidden[centres[:, 1] < -0.1].any()
