"""Sleeves rebuilt as regular tubes.

Reducing a garment to a few hundred triangles leaves each sleeve a coarse prism of long triangles, and carrying that onto an arm tears it into
sheets.  The sleeve is found as the piece of the garment joined to its cuff, its width and depth are measured at stations along its axis, and a
ring of points at each station is joined to the next.  The colour comes from the sleeve it replaces, into a strip added below the atlas.

    python sleeves.py BASE OUT_BASE [--worn worn.json --scale S]       (BASE_mesh.npz and BASE.png, as reduce.py and photo_bake.py write them)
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
BARE = 0.15          # a sleeve the photograph shows covering less than this share of the scan's sleeve is left off
MINIMUM = 0.026      # smallest half-width of a station, in the garment's units (an arm is about 0.025)


def sample_surface(P, F, count=40000, seed=0):
    """``count`` points spread over the triangles by area, and the triangle each lies on."""
    rng = np.random.default_rng(seed); corners = P[F]; area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    owner = rng.choice(len(F), count, p=area / area.sum()); r1, r2 = rng.random(count), rng.random(count); flip = r1 + r2 > 1; r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    weights = np.stack([1 - r1 - r2, r1, r2], 1); return (corners[owner] * weights[:, :, None]).sum(1), owner


#: How near the garment's midline, as a share of its width, a sleeve may come: the surface grown from a cuff that reaches it has left the sleeve.
MIDLINE = 0.05


def find_sleeve(P, F, side, jump=2.0):
    """A mask over the triangles of the sleeve on ``side`` (+1 the x > 0 side): grown from the cuff along the garment until it joins the torso.

    The cuff is the garment's far end on that side, and the axis the long direction of the surface near it.  Slices across the axis, a fiftieth of
    the garment's width thick, are accepted from the cuff inward while the surface in the slice lies within ``jump`` times the radius of the slices
    before; where more than a third of a slice lies outside that, the sleeve has met the torso and the growth stops.  The axis is refitted to what was
    grown, three times.  Sizes come from the garment's own width, so it may be any size and anywhere.  A triangle is in the sleeve when most of its
    surface is, or when two of its corners are the sleeve's.  An empty mask where there is no sleeve, or where the growth comes within ``MIDLINE`` of the garment's width of its middle.
    """
    mask = np.zeros(len(F), bool); points, owner = sample_surface(P, F); x = side * points[:, 0]; width = float(np.ptp(P[:, 0]))
    tip = points[np.argmax(x)]; near = points[np.linalg.norm(points - tip, axis=1) < 0.18 * width]
    if len(near) < 50 or side * (tip[0] - points[:, 0].mean()) < 0.3 * width: return mask      # nothing reaches out on this side
    axis = np.linalg.svd(near - near.mean(0), full_matrices=False)[2][0]; axis *= np.sign(-axis[0] * side)       # from the cuff toward the body
    thick = width / 50; inside = np.zeros(len(points), bool)
    for _ in range(3):
        rel = points - tip; along = rel @ axis; across = np.linalg.norm(rel - along[:, None] * axis, axis=1); inside[:] = False; radius = None
        for k in range(120):
            slab = (along >= k * thick) & (along < (k + 1) * thick) & (across < 0.25 * width)
            if slab.sum() < 10: break
            if radius is not None and (across[slab] > jump * radius).mean() > 1 / 3: break
            keep = slab if radius is None else slab & (across < jump * radius); inside |= keep
            r = float(np.percentile(across[keep], 90)); radius = r if radius is None else max(0.7 * radius + 0.3 * r, 0.5 * radius)
        if inside.sum() < 100: return mask
        found = points[inside]; refit = np.linalg.svd(found - found.mean(0), full_matrices=False)[2][0]; axis = refit * np.sign(refit @ axis)
        tip = found[np.argmax(found @ -axis)]
    share = np.bincount(owner[inside], minlength=len(F)) / np.maximum(np.bincount(owner, minlength=len(F)), 1)
    mask[:] = share > 0.5
    key = np.round(P / 1e-5).astype(np.int64); _, welded = np.unique(key, axis=0, return_inverse=True); welded = welded.ravel()
    mine = np.zeros(welded.max() + 1, bool); mine[welded[F[mask]]] = True
    mask |= mine[welded[F]].sum(1) >= 2                                         # no triangle left hanging by its edge from the sleeve
    if (side * P[np.unique(F[mask])][:, 0]).min() < MIDLINE * width: return np.zeros(len(F), bool)       # grown across the torso or down a leg: a sleeve stays on its own side
    return mask


def arm_masks(P, F, scale, shift, body_P, arms, reach=0.25, smallest=10, beyond=0.10):
    """{side: (mask over the triangles of the garment, the arm's direction from the shoulder)} of the cloth lying against each arm of the fitted body.

    ``P`` is the garment in its own units; ``P * scale + shift`` is where the fit puts it, against ``body_P``, whose ``arms`` ({side: vertex
    indices}) say which body vertices are an arm's.  A triangle belongs to a side's sleeve when its three corners are each nearest an arm vertex of
    that side, within ``reach``, and lies more than ``beyond`` of the arm's length from its shoulder; the largest connected piece of those is kept, if it has
    ``smallest`` triangles.  A side with no such piece has no sleeve.  Short and loose sleeves, which ``find_sleeve`` does not grow from a cuff, are found this way.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    placed = np.asarray(P, float) * scale + shift
    distance, nearest = cKDTree(body_P).query(placed)
    key = np.round(np.asarray(P) / 1e-5).astype(np.int64); _, welded = np.unique(key, axis=0, return_inverse=True); welded = welded.ravel()
    out = {}
    for side, indices in arms.items():
        owned = np.zeros(len(body_P), bool); owned[indices] = True
        mine = owned[nearest] & (distance < reach)
        shoulder = body_P[indices][np.argmin(np.abs(body_P[indices][:, 0]))]
        wrist = body_P[indices][np.argmax(np.linalg.norm(body_P[indices] - shoulder, axis=1))]
        span = wrist - shoulder
        along = ((placed[F].mean(1) - shoulder) @ span) / (span @ span)
        mask = mine[F].all(1) & (along > beyond)
        if mask.sum() < smallest:
            continue
        triangles = np.nonzero(mask)[0]; corners = welded[F[triangles]]; count = welded.max() + 1
        graph = coo_matrix((np.ones(3 * len(triangles)), (np.r_[corners[:, 0], corners[:, 1], corners[:, 2]], np.r_[corners[:, 1], corners[:, 2], corners[:, 0]])), shape=(count, count))
        _, label = connected_components(graph, directed=False); piece = label[corners[:, 0]]
        biggest = np.bincount(piece).argmax()
        keep = triangles[piece == biggest]
        if len(keep) >= smallest:
            found = np.zeros(len(F), bool); found[keep] = True; out[side] = (found, span / np.linalg.norm(span))
    return out


def smoothed(values):
    padded = np.concatenate([values[:1], values, values[-1:]]); return (padded[:-2] + 2 * padded[1:-1] + padded[2:]) / 4


class Sleeve:
    """A sleeve's axis and its measured profile; ``ring(t)`` is the outline at fraction ``t`` of its length."""

    def __init__(self, P, F, mask, side, length=None, axis=None):
        points = P[np.unique(F[mask])]; self.centre = points.mean(0)
        self.axis = np.linalg.svd(points - self.centre, full_matrices=False)[2][0] if axis is None else np.asarray(axis, float)       # a stub shorter than it is wide has no long direction of its own
        self.axis = self.axis * np.sign(self.axis[0]) * side
        reference = [0.0, 0.0, 1.0] if abs(self.axis[2]) < 0.9 else [0.0, 1.0, 0.0]
        self.across = np.cross(self.axis, reference); self.across /= np.linalg.norm(self.across); self.depth = np.cross(self.across, self.axis)
        rel = points - self.centre; s = rel @ self.axis; lat, dep = rel @ self.across, rel @ self.depth
        self.start, self.stop = float(s.min()), float(s.max())
        if length is not None and length < self.stop - self.start:            # only the part of the sleeve nearest the shoulder
            self.stop = self.start + length; kept = s <= self.stop + 0.5 * length / (STATIONS - 1); s, lat, dep = s[kept], lat[kept], dep[kept]
        step = (self.stop - self.start) / (STATIONS - 1)
        centres, halves = np.zeros((STATIONS, 2)), np.zeros((STATIONS, 2))
        for i in range(STATIONS):
            gap = np.abs(s - (self.start + i * step)); near = gap < 0.75 * step
            if near.sum() < 8: near = gap <= np.sort(gap)[min(7, len(gap) - 1)]        # a station the surface skips takes its nearest points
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


AMBIGUOUS = 22.0     # distance in Lab (lightness counting a third) within which a sleeve's colour is taken for skin


def skin_like(P, F, uv, mask, tex, W, H0, S, hand) -> bool:
    """Whether the mean colour of the garment triangles in ``mask`` is near the hand colour ``hand`` (Lab), so that the photograph cannot tell them from the arm."""
    from arms import to_lab
    corners = uv[F[mask]].mean(1) * np.array([S / W, S / H0])
    rgb = tex[np.clip((corners[:, 1] * H0).astype(int), 0, H0 - 1), np.clip((corners[:, 0] * W).astype(int), 0, W - 1)]
    mean = to_lab(rgb.mean(0))
    return bool(np.linalg.norm((mean - np.asarray(hand)) * [0.35, 1.0, 1.0]) < AMBIGUOUS)


def rebuild(P, F, uv, texture, sides=(1, -1), worn=None, scale=1.0, masks=None, skin=None, roots=None):
    """The garment (P, F, uv with v down, texture) with its sleeves replaced; returns the same four, the texture square again with a strip added, and each side's profile.

    ``worn`` is the length in metres of each arm that the person's photograph shows covered, from the shoulder ({side: metres}); ``scale`` is the garment's
    units to metres.  A sleeve longer than that is cut to it, taking its colour from the end nearest the shoulder and marked ``anchored`` in its profile so
    that ``placer`` puts it at the shoulder, and a side whose arm is shown bare gets no sleeve at all.  A side not in ``worn`` keeps the scan's sleeve.

    ``skin`` ({side: Lab colour of the hand in the photograph}) says where a reading of ``worn`` is trusted: a sleeve whose colour in the scan lies within
    ``AMBIGUOUS`` of it could not be told from the arm in the photograph, and its ``worn`` is ignored.

    ``roots`` (``arm_masks`` with ``beyond`` below zero) is all the cloth lying against each arm, shoulder included, and is removed where the arm is shown bare.

    ``masks`` (from ``arm_masks``) names the cloth lying against each arm: it is the sleeve where ``find_sleeve`` finds none, and is removed with the sleeve where it finds one."""
    W, H0 = texture.size; S = max(W, H0) + STRIP
    colour = np.zeros((S - H0, S, 3), np.uint8); tex = np.asarray(texture.convert('RGB'))
    remove = np.zeros(len(F), bool); new_pos, new_tri, new_uv = [], [], []; base = len(P); profile = {}
    uv = uv * np.array([W / S, H0 / S])                                       # the old pictures keep their pixels
    for k, side in enumerate(sides):
        mask = find_sleeve(P, F, side)
        axis = None
        if masks and side in masks:
            against, arm_axis = masks[side]
            axis = arm_axis if not mask.any() else None                      # a sleeve the growth from the cuff found keeps the axis it measured
            mask = mask | against                                            # cloth against the arm that the growth did not reach goes with the sleeve
        if not mask.any(): print('sleeve %+d: none found' % side); continue                  # a sleeveless side keeps its garment as it is
        remove |= mask; whole = Sleeve(P, F, mask, side, axis=axis); full = whole.stop - whole.start
        limit = None if worn is None or side not in worn else worn[side] / scale
        if limit is not None and skin and side in skin and skin_like(P, F, uv, mask, tex, W, H0, S, skin[side]): limit = None
        if limit is not None and limit < BARE * full:
            print('sleeve %+d: the photograph shows the arm bare' % side)
            if roots and side in roots: remove |= roots[side][0]                  # the scan's sleeve down to its shoulder: no stub is left on a bare arm
            continue
        anchored = limit is not None and limit < full; sleeve = Sleeve(P, F, mask, side, limit, axis) if anchored else whole
        print('sleeve %+d: %d triangles replaced by %d; axis %s, length %.2f, half-width %.3f..%.3f, half-depth %.3f..%.3f' % (
            side, mask.sum(), 2 * RING * (STATIONS - 1), sleeve.axis.round(2), sleeve.stop - sleeve.start, sleeve.halves[:, 0].min(), sleeve.halves[:, 0].max(), sleeve.halves[:, 1].min(), sleeve.halves[:, 1].max()))
        profile[str(side)] = {'length': sleeve.stop - sleeve.start, 'halves': sleeve.halves.tolist(), 'anchored': bool(anchored)}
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
    import argparse
    import json

    ap = argparse.ArgumentParser(description='Rebuild a garment\'s sleeves as tubes.')
    ap.add_argument('base', help='BASE_mesh.npz and BASE.png, as reduce.py and photo_bake.py write them')
    ap.add_argument('out')
    ap.add_argument('--worn', help='worn.json from arms.py: the length of each arm the person\'s photograph shows covered')
    ap.add_argument('--scale', type=float, default=1.0, help='the garment\'s units to metres, with --worn')
    ap.add_argument('--fit', help='the fit stage\'s directory (fit.npy, fit_state.npz): cloth lying against an arm of the fitted body is that side\'s sleeve where no cuff is found')
    a = ap.parse_args()
    d = np.load(a.base + '_mesh.npz'); P, F, uv = d['Q'], d['F'], d['uv']; texture = Image.open(a.base + '.png')
    read = json.load(open(a.worn)) if a.worn else {}
    worn = {int(side): found['worn'] for side, found in read.items()} or None
    skin = {int(side): found['hand'] for side, found in read.items()} or None
    masks = roots = None
    if a.fit:
        import os

        import arms

        x = np.load(os.path.join(a.fit, 'fit.npy')); state = np.load(os.path.join(a.fit, 'fit_state.npz'))
        neutral = arms.neutral_arms()
        masks = arm_masks(P, F, float(x[0]), x[1:4], state['body_P'], neutral)
        roots = arm_masks(P, F, float(x[0]), x[1:4], state['body_P'], neutral, beyond=-1.0)
    P2, F2, uv2, tex, profile = rebuild(P, F, uv, texture, worn=worn, scale=a.scale, masks=masks, skin=skin, roots=roots)
    json.dump({'size': tex.size[0], 'sides': profile}, open(a.out + '_sleeves.json', 'w'))
    import surface
    N = surface.vertex_normals(P2, F2); np.savez(a.out + '_mesh.npz', Q=P2, F=F2, uv=uv2, N=N); tex.save(a.out + '.png'); print('wrote', a.out, len(F2), 'triangles')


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
    from the wrist back for as long as the sleeve was, or to the shoulder if that would leave less than a third of the arm uncovered.
    """
    def place(P, uv, names, heads, arms, scale):
        P = P.copy(); h = lambda n: heads[list(names).index(n)]; row = uv[:, 1] * size; strip = row >= size - STRIP + 0.5 * MARGIN; half = size // 2
        for side, sg in (('left', 1), ('right', -1)):
            if str(sg) not in profile: continue                                  # no sleeve was found on this side
            info = profile[str(sg)]; mine = np.nonzero(strip & ((uv[:, 0] < 0.5) == (sg == 1)))[0]
            if not len(mine): continue
            upper, elbow, wrist = h(side + 'UpperArm'), h(side + 'LowerArm'), h(side + 'Hand')
            joints = [upper - 0.04 * (elbow - upper) / np.linalg.norm(elbow - upper), upper, elbow, wrist]
            reach = float(np.linalg.norm(np.diff(np.asarray(joints), axis=0), axis=1).sum()); cuff = reach - 0.015; first = max(cuff - info['length'] * scale, 0.0)
            if first < 0.3 * reach: first = 0.0                                  # a sleeve that nearly reaches the shoulder is taken to
            if info.get('anchored'): first = 0.0; cuff = min(info['length'] * scale, cuff)       # cut to what the photograph shows: from the shoulder
            grid = np.linspace(0, 1, len(info['halves'])); halves = np.array(info['halves'])
            for index in mine:
                t = float(np.clip((row[index] - (size - STRIP) - MARGIN) / (STRIP - 2 * MARGIN), 0, 1)); ring = ((uv[index, 0] * size - (0 if sg == 1 else half)) / half - INSET) / (1 - 2 * INSET)
                distance = first + t * (cuff - first); point, tangent = chain_point(joints, distance)
                across = np.cross(tangent, [0.0, 0.0, 1.0]); across /= np.linalg.norm(across); depth = np.cross(across, tangent)
                r = arm_radius(arms[side], joints, distance) + clearance; a = max(np.interp(t, grid, halves[:, 0]) * scale, r); b = max(np.interp(t, grid, halves[:, 1]) * scale, r)
                angle = 2 * np.pi * ring; P[index] = point + a * np.cos(angle) * across + b * np.sin(angle) * depth
        return P
    return place


def tube_vertices(uv, size, side):
    """Indices of the vertices of the sleeve tubes of ``side`` (1 the x > 0 side) among a rebuilt garment's: those in that side's half of the strip below the picture.  ``uv`` has v down."""
    row = uv[:, 1] * size
    return np.nonzero((row >= size - STRIP + 0.5 * MARGIN) & ((uv[:, 0] < 0.5) == (side == 1)))[0]


def tube_axes(P, uv, size):
    """{side: (centres of the stations, radius)} of the sleeve tubes among the garment's vertices ``P`` (found by their place in the atlas)."""
    row = uv[:, 1] * size; strip = row >= size - STRIP + 0.5 * MARGIN; found = {}
    for sg in (1, -1):
        mine = np.nonzero(strip & ((uv[:, 0] < 0.5) == (sg == 1)))[0]
        if not len(mine): continue
        stations = np.round(row[mine]).astype(int); order = np.unique(stations)
        centres = np.array([P[mine[stations == s]].mean(0) for s in order]); radius = float(np.median([np.linalg.norm(P[mine[stations == s]] - c, axis=1).mean() for s, c in zip(order, centres)]))
        found[sg] = (centres, radius)
    return found


def remove_leftovers(P, T, uv, size, body=None, factor=1.6, skip=0.10, loose=12, reach=2.0, flare=2.6, away=0.04, near=0.03):
    """``T`` without the triangles of the old sleeves that the tubes did not replace.

    A triangle with no tube vertex is dropped when it lies within ``factor`` times a tube's radius of its axis and further than ``skip`` from its
    shoulder end: the garment inside its own sleeve can only be what was left of the sleeve, while a shoulder pad or a collar lies near the shoulder.  A
    connected piece of fewer than ``loose`` triangles within ``reach`` times the radius is dropped wherever it lies along the tube: a pad is part of
    the garment's main surface, so a small piece cut off from it beside an arm is a scrap of that arm's sleeve.  With the ``body`` surface, triangles
    within ``flare`` times the radius of an axis that stand more than ``away`` from the body are dropped too: the part of an old sleeve that flares past
    its tube, which the torso panel hugging the body is not; the collar and shoulder pad, which project to the very end of the tube, are spared by ``near``.
    """
    row = uv[:, 1] * size; strip = row >= size - STRIP + 0.5 * MARGIN; free = ~strip[T].any(1); centre = P[T].mean(1); drop = np.zeros(len(T), bool)
    label = fuse.pieces(P, T); small = np.bincount(label)[label] < loose
    standing = body.signed(centre)[0] > away if body is not None else np.zeros(len(T), bool)
    for centres, radius in tube_axes(P, uv, size).values():
        best = np.full(len(T), np.inf); along = np.zeros(len(T)); start = 0.0
        for a, b in zip(centres[:-1], centres[1:]):
            length = float(np.linalg.norm(b - a)); t = np.clip(((centre - a) @ (b - a)) / max((b - a) @ (b - a), 1e-12), 0, 1)
            d = np.linalg.norm(centre - (a + t[:, None] * (b - a)), axis=1); closer = d < best; best[closer] = d[closer]; along[closer] = start + t[closer] * length; start += length
        drop |= free & (best < factor * radius) & (along > skip)
        drop |= free & small & (best < reach * radius)
        drop |= free & standing & (best < flare * radius) & (along > near)
    keep = ~drop; kept = T[keep]
    if len(kept):                                                               # what the drops cut off: a piece that was part of something larger and is now small
        cut = fuse.pieces(P, kept); sizes = np.bincount(cut)[cut]; was = np.bincount(label)[label][keep]
        debris = (sizes < loose) & (was >= loose) & ~strip[kept].any(1)
        if body is not None:                                                    # a small piece standing off the body is debris wherever it came from
            distance = body.signed(P[kept].mean(1))[0]; mean = np.bincount(cut, weights=distance) / np.maximum(np.bincount(cut), 1)
            debris |= (sizes < loose) & (mean[cut] > away) & ~strip[kept].any(1)
        kept = kept[~debris]
    return kept
