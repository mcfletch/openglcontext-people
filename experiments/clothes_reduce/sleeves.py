"""Sleeves rebuilt as regular tubes.

Reducing a garment to a few hundred triangles leaves each sleeve a coarse prism of long triangles, and carrying that onto an arm tears it into
sheets.  The sleeve is found as the piece of the garment joined to its cuff, its width and depth are measured at stations along its axis, and a
ring of points at each station is joined to the next.  The colour comes from the sleeve it replaces, into a strip added below the atlas.

    python sleeves.py BASE OUT_BASE        (BASE_mesh.npz and BASE.png, as reduce.py and photo_bake.py write them)
"""
import sys
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

import fuse

INSET = 0.01         # share of a sleeve's strip left clear at each side, so the two sleeves' pictures never meet
MARGIN = 2           # pixel rows of the strip left clear above and below the sleeves' pictures, so a vertex on the old atlas's edge is never taken for a sleeve's
RING = 10            # points round a station
STATIONS = 9         # stations along a sleeve
STRIP = 256          # rows added below the atlas for the sleeves' colour; the atlas is padded on the right to stay square
MINIMUM = 0.026      # smallest half-width of a station, in the garment's units (an arm is about 0.025)


def find_sleeve(P, F, side, x0=0.17, y0=-0.05, y1=0.33):
    """A mask over the triangles of the sleeve on ``side`` (+1 the x > 0 side): the piece of the triangles in the region that holds the cuff."""
    centres = P[F].mean(1); inside = np.nonzero((side * centres[:, 0] > x0) & (centres[:, 1] > y0) & (centres[:, 1] < y1))[0]
    mask = np.zeros(len(F), bool)
    if not len(inside): return mask
    label = fuse.pieces(P, F[inside]); cuff = label[np.argmax(side * centres[inside, 0])]
    mask[inside[label == cuff]] = True; return mask


def smoothed(values):
    padded = np.concatenate([values[:1], values, values[-1:]]); return (padded[:-2] + 2 * padded[1:-1] + padded[2:]) / 4


class Sleeve:
    """A sleeve's axis and its measured profile; ``ring(t)`` is the outline at fraction ``t`` of its length."""

    def __init__(self, P, F, mask, side):
        points = P[np.unique(F[mask])]; self.centre = points.mean(0)
        self.axis = np.linalg.svd(points - self.centre, full_matrices=False)[2][0]; self.axis *= np.sign(self.axis[0]) * side
        self.across = np.cross(self.axis, [0.0, 0.0, 1.0]); self.across /= np.linalg.norm(self.across); self.depth = np.cross(self.across, self.axis)
        rel = points - self.centre; s = rel @ self.axis; lat, dep = rel @ self.across, rel @ self.depth
        self.start, self.stop = float(s.min()), float(s.max()); step = (self.stop - self.start) / (STATIONS - 1)
        centres, halves = np.zeros((STATIONS, 2)), np.zeros((STATIONS, 2))
        for i in range(STATIONS):
            near = np.abs(s - (self.start + i * step)) < 0.75 * step
            for k, values in enumerate((lat, dep)):
                lo, hi = np.percentile(values[near], [4, 96]); centres[i, k], halves[i, k] = 0.5 * (lo + hi), max(0.5 * (hi - lo), MINIMUM)
        self.centres = np.stack([smoothed(centres[:, k]) for k in range(2)], 1); self.halves = np.stack([smoothed(halves[:, k]) for k in range(2)], 1)

    def stations(self, t):
        s = self.start + t * (self.stop - self.start); grid = np.linspace(0, 1, STATIONS)
        c = np.array([np.interp(t, grid, self.centres[:, k]) for k in range(2)]); h = np.array([np.interp(t, grid, self.halves[:, k]) for k in range(2)])
        return s, c, h

    def point(self, t, u):
        """The surface at fraction ``t`` along the sleeve and ``u`` (0 to 1) round it."""
        s, c, h = self.stations(t); a = 2 * np.pi * u
        return self.centre + s * self.axis + (c[0] + h[0] * np.cos(a)) * self.across + (c[1] + h[1] * np.sin(a)) * self.depth


def tube(sleeve, base_vertex, x0, width, size, top):
    """(positions, triangles, uv) of the tube; its colour is the part of the strip of the square ``size`` atlas that starts at column ``x0``, row ``top``, ``width`` wide."""
    ts = np.linspace(0, 1, STATIONS); us = np.linspace(0, 1, RING + 1)
    pos = np.array([sleeve.point(t, u) for t in ts for u in us]); tri = []
    for i in range(STATIONS - 1):
        for j in range(RING):
            a, b = i * (RING + 1) + j, i * (RING + 1) + j + 1; c, d = a + RING + 1, b + RING + 1; tri += [(a, b, d), (a, d, c)]
    tri = np.array(tri); n = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    out = np.array([sleeve.point(ts[k // (RING + 1)], us[k % (RING + 1)]) - (sleeve.centre + sleeve.stations(ts[k // (RING + 1)])[0] * sleeve.axis) for k in tri[:, 0]])
    if ((n * out).sum(1) < 0).mean() > 0.5: tri = tri[:, [0, 2, 1]]
    uv = np.array([((x0 + (INSET + (1 - 2 * INSET) * u) * width) / size, (top + MARGIN + (STRIP - 2 * MARGIN) * t) / size) for t in ts for u in us])
    return pos, tri + base_vertex, uv


def rebuild(P, F, uv, texture, sides=(1, -1)):
    """The garment (P, F, uv with v down, texture) with its sleeves replaced; returns the same four, the texture square again with a strip added, and each side's profile."""
    W, H0 = texture.size; S = max(W, H0) + STRIP
    colour = np.zeros((S - H0, S, 3), np.uint8); tex = np.asarray(texture.convert('RGB'))
    remove = np.zeros(len(F), bool); new_pos, new_tri, new_uv = [], [], []; base = len(P); profile = {}
    uv = uv * np.array([W / S, H0 / S])                                       # the old pictures keep their pixels
    for k, side in enumerate(sides):
        mask = find_sleeve(P, F, side); remove |= mask; sleeve = Sleeve(P, F, mask, side)
        print('sleeve %+d: %d triangles replaced by %d; axis %s, length %.2f, half-width %.3f..%.3f, half-depth %.3f..%.3f' % (
            side, mask.sum(), 2 * RING * (STATIONS - 1), sleeve.axis.round(2), sleeve.stop - sleeve.start, sleeve.halves[:, 0].min(), sleeve.halves[:, 0].max(), sleeve.halves[:, 1].min(), sleeve.halves[:, 1].max()))
        profile[str(side)] = {'length': sleeve.stop - sleeve.start, 'halves': sleeve.halves.tolist()}
        x0 = k * (S // 2); half = S // 2
        # colour: the sleeve being replaced, sampled densely, found by the nearest to each texel's place on the tube
        rng = np.random.default_rng(k); tris = F[mask]; corners = P[tris]; area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        pick = rng.choice(len(tris), 60000, p=area / area.sum()); r1, r2 = rng.random(len(pick)), rng.random(len(pick)); fl = r1 + r2 > 1; r1[fl], r2[fl] = 1 - r1[fl], 1 - r2[fl]
        bary = np.stack([1 - r1 - r2, r1, r2], 1); sample = (corners[pick] * bary[:, :, None]).sum(1); suv = (uv[tris[pick]] * bary[:, :, None]).sum(1) * np.array([S / W, S / H0])
        sample_colour = tex[np.clip((suv[:, 1] * H0).astype(int), 0, H0 - 1), np.clip((suv[:, 0] * W).astype(int), 0, W - 1)]; tree = cKDTree(sample)
        yy, xx = np.mgrid[0:STRIP, 0:half]; t = np.clip((yy + 0.5 - MARGIN) / (STRIP - 2 * MARGIN), 0, 1); u = (xx + 0.5) / half
        place = np.array([sleeve.point(a, b) for a, b in zip(t.ravel(), np.clip((u.ravel() - INSET) / (1 - 2 * INSET), 0, 1))]); colour[:STRIP, x0:x0 + half] = sample_colour[tree.query(place)[1]].reshape(STRIP, half, 3)
        p, tr, tuv = tube(sleeve, base, x0, half, S, H0); new_pos.append(p); new_tri.append(tr); new_uv.append(tuv); base += len(p)
    keep = ~remove; used = np.unique(F[keep]); remap = -np.ones(len(P), np.int64); remap[used] = np.arange(len(used))
    P2 = np.concatenate([P[used]] + new_pos); uv2 = np.concatenate([uv[used]] + new_uv); shift = len(used) - len(P)
    F2 = np.concatenate([remap[F[keep]]] + [t + shift for t in new_tri])
    out = Image.new('RGB', (S, S)); out.paste(texture.convert('RGB'), (0, 0)); out.paste(Image.fromarray(colour), (0, H0))
    return P2, F2, uv2, out, profile


if __name__ == '__main__':
    base, out = sys.argv[1], sys.argv[2]
    d = np.load(base + '_mesh.npz'); P, F, uv = d['Q'], d['F'], d['uv']; texture = Image.open(base + '.png')
    P2, F2, uv2, tex, profile = rebuild(P, F, uv, texture)
    import json; json.dump({'size': tex.size[0], 'sides': profile}, open(out + '_sleeves.json', 'w'))
    import surface
    N = surface.vertex_normals(P2, F2); np.savez(out + '_mesh.npz', Q=P2, F=F2, uv=uv2, N=N); tex.save(out + '.png'); print('wrote', out, len(F2), 'triangles')


def chain_point(joints, distance):
    """(point, tangent) at ``distance`` along the polyline ``joints`` (shoulder, elbow, wrist), extended straight past both ends; the tangent turns smoothly at the elbow."""
    joints = np.asarray(joints, float); legs = joints[1:] - joints[:-1]; length = np.linalg.norm(legs, axis=1); unit = legs / length[:, None]
    ends = np.concatenate([[0.0], np.cumsum(length)])
    k = int(np.clip(np.searchsorted(ends, distance, side='right') - 1, 0, len(legs) - 1)); point = joints[k] + unit[k] * (distance - ends[k])
    blend = 0.06; tangent = unit[k].copy()
    for j in range(1, len(legs)):                                        # turn from one leg to the next within ``blend`` of the joint between them
        w = np.clip((distance - ends[j] + blend) / (2 * blend), 0.0, 1.0); w = w * w * (3 - 2 * w)
        tangent = (1 - w) * unit[j - 1] + w * unit[j] if abs(distance - ends[j]) < blend else (unit[j] if distance >= ends[j] else unit[j - 1])
    return point, tangent / np.linalg.norm(tangent)


def arm_radius(body, joints, distance, window=0.03, reach=0.12):
    """The largest distance from the arm's line, among body vertices within ``window`` of ``distance`` along it, up to ``reach``: the arm's radius there."""
    joints = np.asarray(joints, float); legs = joints[1:] - joints[:-1]; length = np.linalg.norm(legs, axis=1); ends = np.concatenate([[0.0], np.cumsum(length)])
    best = 0.0
    for k in range(len(legs)):
        unit = legs[k] / length[k]; along = (body - joints[k]) @ unit; radial = np.linalg.norm((body - joints[k]) - along[:, None] * unit, axis=1)
        near = (np.abs(along + ends[k] - distance) < window) & (along > -0.02) & (along < length[k] + 0.02) & (radial < reach)
        if near.sum() > 3: best = max(best, float(np.percentile(radial[near], 97)))
    return best


def placer(profile, size, clearance=0.012):
    """A function that puts the sleeve tubes of ``rebuild`` along the arms of a figure.

    ``size`` is the atlas's side in pixels.  The function takes the garment's vertices ``P`` and ``uv`` (v down), the rig's bone ``names`` and
    ``heads``, the rest positions of the body vertices bound to each arm (``arms``, keyed 'left' and 'right') and the ``scale`` of the garment's units to metres, and returns ``P`` with every tube vertex
    on a ring round the shoulder-elbow-wrist line: the measured half-width and half-depth, no smaller than the arm's radius plus ``clearance``,
    for as much of the arm as the sleeve was long.
    """
    def place(P, uv, names, heads, arms, scale):
        P = P.copy(); h = lambda n: heads[list(names).index(n)]; row = uv[:, 1] * size; strip = row >= size - STRIP + 0.5 * MARGIN; half = size // 2
        for side, sg in (('left', 1), ('right', -1)):
            info = profile[str(sg)]; mine = np.nonzero(strip & ((uv[:, 0] < 0.5) == (sg == 1)))[0]
            if not len(mine): continue
            upper, elbow, wrist = h(side + 'UpperArm'), h(side + 'LowerArm'), h(side + 'Hand')
            joints = [upper - 0.04 * (elbow - upper) / np.linalg.norm(elbow - upper), upper, elbow, wrist]
            reach = float(np.linalg.norm(np.diff(np.asarray(joints), axis=0), axis=1).sum()); cuff = min(info['length'] * scale, reach - 0.03)
            grid = np.linspace(0, 1, len(info['halves'])); halves = np.array(info['halves'])
            for index in mine:
                t = float(np.clip((row[index] - (size - STRIP) - MARGIN) / (STRIP - 2 * MARGIN), 0, 1)); ring = ((uv[index, 0] * size - (0 if sg == 1 else half)) / half - INSET) / (1 - 2 * INSET)
                distance = t * cuff; point, tangent = chain_point(joints, distance)
                across = np.cross(tangent, [0.0, 0.0, 1.0]); across /= np.linalg.norm(across); depth = np.cross(across, tangent)
                r = arm_radius(arms[side], joints, distance) + clearance; a = max(np.interp(t, grid, halves[:, 0]) * scale, r); b = max(np.interp(t, grid, halves[:, 1]) * scale, r)
                angle = 2 * np.pi * ring; P[index] = point + a * np.cos(angle) * across + b * np.sin(angle) * depth
        return P
    return place
