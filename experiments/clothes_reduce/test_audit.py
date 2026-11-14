"""Tests for ``audit``."""
import numpy as np

import audit
import fuse
from test_fuse import sphere


def shard(centre, size=0.05):
    a = np.array(centre, float); return np.array([a, a + [size, 0, 0], a + [0, size, 0]]), np.array([[0, 1, 2]])


def test_a_clean_shell_has_no_loose_pieces_and_a_shard_beside_it_is_one():
    P, T = sphere(1.1); assert audit.loose_pieces(P, T).ok
    p, t = shard([3.0, 0, 0]); P2 = np.concatenate([P, p]); T2 = np.concatenate([T, t + len(P)])
    found = audit.loose_pieces(P2, T2, smallest=12, limit=0.0); assert not found.ok and '1 pieces' in found.note


def test_a_scrap_standing_far_from_the_body_is_found_and_a_large_flare_is_not():
    body = fuse.Surface(*sphere(1.0)); P, T = sphere(1.05)
    assert audit.protrusions(body, P, T).ok
    p, t = shard([1.6, 0, 0]); found = audit.protrusions(body, np.concatenate([P, p]), np.concatenate([T, t + len(P)]))
    assert not found.ok and found.value == 1.0


def test_a_piece_wound_toward_the_body_is_counted():
    body = fuse.Surface(*sphere(1.0)); P, T = sphere(1.02)
    assert audit.winding(body, P, T).ok
    turned = audit.winding(body, P, T[:, [0, 2, 1]])
    assert not turned.ok and turned.value == 1.0


def test_a_few_faces_toward_the_body_in_a_piece_wound_outward_are_not_a_winding_fault():
    body = fuse.Surface(*sphere(1.0)); P, T = sphere(1.02); T = T.copy(); T[:20] = T[:20][:, [0, 2, 1]]
    assert audit.winding(body, P, T).ok
    assert audit.inner_lips(body, P, T).value > 0.0


def test_a_vertex_thrown_across_the_garment_makes_stretched_triangles():
    P, T = sphere(1.02)
    assert audit.stretched(P, T, longest=0.5).ok
    thrown = P.copy(); thrown[T[0, 0]] += [3.0, 0.0, 0.0]
    found = audit.stretched(thrown, T, longest=0.5)
    assert not found.ok and found.value >= 1


def test_a_small_cluster_that_stays_near_the_body_is_not_a_scrap():
    body = fuse.Surface(*sphere(1.0)); P, T = sphere(1.05)
    p, t = shard([1.2, 0, 0]); found = audit.protrusions(body, np.concatenate([P, p]), np.concatenate([T, t + len(P)]))
    assert found.ok
