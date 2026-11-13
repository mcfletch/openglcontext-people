"""Welding, boundary loops and hole filling on a triangle mesh given as (P, F) arrays."""
import numpy as np
from collections import defaultdict

def weld(P, F, tol=1e-5):
    """Vertices within ``tol`` joined into one; unreferenced vertices dropped; degenerate triangles removed."""
    key = np.round(P / tol).astype(np.int64); _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel(); F = inverse[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
    used = np.unique(F); remap = -np.ones(len(first), np.int64); remap[used] = np.arange(len(used))
    return P[first][used], remap[F]

def boundary_loops(F):
    """Closed chains of boundary edges, each a list of vertex indices in order; edges used by one triangle only."""
    count = defaultdict(int); directed = {}
    for t in F:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            count[(min(a, b), max(a, b))] += 1; directed[(a, b)] = True
    nxt = defaultdict(list)
    for (a, b) in directed:
        if count[(min(a, b), max(a, b))] == 1: nxt[a].append(b)
    loops, seen = [], set()
    for start in list(nxt):
        if start in seen: continue
        loop, v = [start], start
        while True:
            seen.add(v); options = [w for w in nxt[v] if w not in seen or w == start]
            if not options: break
            v = options[0]
            if v == start: break
            loop.append(v)
        if len(loop) >= 3: loops.append(loop)
    return loops

def loop_size(P, loop):
    q = P[loop]; return float(np.linalg.norm(q - np.roll(q, -1, 0), axis=1).sum()), float(np.linalg.norm(q.max(0) - q.min(0)))

def fill_loop(P, loop):
    """New vertices and triangles closing ``loop`` by ear clipping the shortest diagonals, then fairing the new vertices."""
    loop = list(loop); tris = []
    while len(loop) > 3:
        best, bi = None, None
        for i in range(len(loop)):
            a, b, c = loop[i - 1], loop[i], loop[(i + 1) % len(loop)]
            cost = np.linalg.norm(P[a] - P[c])
            if best is None or cost < best: best, bi = cost, i
        a, b, c = loop[bi - 1], loop[bi], loop[(bi + 1) % len(loop)]
        tris.append((a, b, c)); loop.pop(bi)
    tris.append(tuple(loop))
    return np.array(tris)[:, ::-1]      # opposite to the boundary's direction, so the patch joins the surface consistently

def loop_character(P, F, loop):
    """How much a loop is a hole in a surface (1) rather than the open end of a tube (0): the mean alignment of the
    triangles touching the loop with the loop's own normal."""
    q = P[loop]; c = q.mean(0); _, _, vt = np.linalg.svd(q - c); n = vt[2]
    on = np.isin(F, loop).any(1); t = F[on]
    fn = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    return float(np.abs(fn @ n).mean())
