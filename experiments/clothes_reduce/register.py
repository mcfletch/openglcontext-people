"""Registering a scanned surface to the photographs it was made from.

A scan reconstructed from images places an edge (a zipper, a belt, a blade) a few centimetres from where the photo has it.  The
scan's own colour texture shows the same features as the photo, so a dense flow from the scan's albedo, rendered in a photo's
orthographic view, to the photo is the offset at each pixel; the vertices that face that view are moved across the image plane by it.
"""
import numpy as np
from scipy import ndimage as ndi

def render_albedo(view, P, F, uv, tex, background):
    """The scan (P, F with per-corner texture coordinates ``uv`` of shape (len(F), 3, 2), v down) as seen by ``view``, on ``background``.
    Returns (image, covered mask)."""
    H, W = background.shape[:2]; th, tw = tex.shape[:2]
    q = view.project(P)[F]; z = view.depth(P)[F]; Z = np.full((H, W), -1e9, np.float32); img = background.copy(); cov = np.zeros((H, W), bool)
    x0 = np.floor(q[:, :, 0].min(1)).astype(int); x1 = np.ceil(q[:, :, 0].max(1)).astype(int); y0 = np.floor(q[:, :, 1].min(1)).astype(int); y1 = np.ceil(q[:, :, 1].max(1)).astype(int)
    for k in range(len(F)):
        xa, xb, ya, yb = max(x0[k], 0), min(x1[k], W - 1), max(y0[k], 0), min(y1[k], H - 1)
        if xb < xa or yb < ya: continue
        a, b, c = q[k]; d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-9: continue
        xs, ys = np.meshgrid(np.arange(xa, xb + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
        l1 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / d; l2 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / d; l3 = 1 - l1 - l2
        inside = (l1 >= -0.01) & (l2 >= -0.01) & (l3 >= -0.01)
        zz = l1 * z[k, 0] + l2 * z[k, 1] + l3 * z[k, 2]; sub = Z[ya:yb + 1, xa:xb + 1]; upd = inside & (zz > sub)
        if not upd.any(): continue
        sub[upd] = zz[upd]
        t = l1[upd, None] * uv[k, 0] + l2[upd, None] * uv[k, 1] + l3[upd, None] * uv[k, 2]
        col = tex[np.clip((t[:, 1] * th).astype(int), 0, th - 1), np.clip((t[:, 0] * tw).astype(int), 0, tw - 1)]
        yy, xx = np.nonzero(upd); img[ya + yy, xa + xx] = col; cov[ya + yy, xa + xx] = True
    return img, cov

def classes(img, sigma=1.5):
    """Maps in 0..120 of where ``img`` (RGB, 0..255) is bright and neutral, tan, red-brown and dark: the colours the scan and the photo share."""
    img = img.astype(np.float32); r, g, b = img[..., 0], img[..., 1], img[..., 2]
    lum = img @ np.array([.3, .59, .11], np.float32); sat = (img.max(2) - img.min(2)) / np.maximum(img.max(2), 1)
    masks = [(lum > 110) & (sat < .3), (r > b + 12) & (lum > 55) & (sat < .45), (r > g + 15) & (g >= b) & (sat > .4) & (lum > 35), lum < 45]
    return np.stack([ndi.gaussian_filter(m.astype(np.float32), sigma) * 120 for m in masks], -1)

def flow(a, b, radius=16, block=15, step=2, confidence=0.6, spread=6.0):
    """Dense shift (dx, dy) in pixels such that ``a(x)`` matches ``b(x + shift(x))``, for the class maps ``a`` and ``b``.

    Every integer shift within ``radius * step`` pixels is tried for a ``block`` of ``a``, on every ``step``-th pixel; a
    shift counts where it halves the mismatch of no shift to ``confidence`` or better, and the shifts that count are averaged over
    ``spread`` pixels, each axis in proportion to the gradient across it, which leaves zero where nothing matched and takes the shift along a line,
    which one block cannot show, from where the line ends or bends."""
    a2, b2 = a[::step, ::step], b[::step, ::step]; w = 1.0 / (a2.reshape(-1, a2.shape[2]).std(0) + 1e-3); a2, b2 = a2 * w, b2 * w
    best = np.full(a2.shape[:2], 1e30, np.float32); shift = np.zeros(a2.shape[:2] + (2,), np.float32); none = None
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            err = ndi.uniform_filter(((a2 - np.roll(b2, (-dy, -dx), axis=(0, 1))) ** 2).sum(2), block)
            if dx == 0 and dy == 0: none = err
            better = err < best; best[better] = err[better]; shift[better] = (dx, dy)
    trusted = ((best < confidence * none) & (none > 1.0)).astype(np.float32)
    # a block shows the shift across a line and none along it: each axis counts in proportion to the image gradient across it
    gy, gx = np.gradient(a2, axis=(0, 1)); jx = ndi.uniform_filter((gx ** 2).sum(2), block); jy = ndi.uniform_filter((gy ** 2).sum(2), block)
    strongest = np.maximum(np.maximum(jx, jy), 1e-6); seen = np.stack([(jx / strongest) ** 2, (jy / strongest) ** 2], -1)
    small = np.zeros(a2.shape[:2] + (2,), np.float32)
    for i in range(2):
        w = trusted * seen[..., i]; num = ndi.gaussian_filter(shift[..., i] * w, spread / step); den = ndi.gaussian_filter(w, spread / step)
        small[..., i] = num / np.maximum(den, 1e-3) * (den > 0.05)
    full = np.stack([ndi.zoom(small[..., i], step, order=1) for i in range(2)], -1) * step
    out = np.zeros(a.shape[:2] + (2,), np.float32); out[:full.shape[0], :full.shape[1]] = full[:a.shape[0], :a.shape[1]]; return out

def vertex_shift(views, flows, P, N, facing=(0.45, 0.85), vertical=0.0):
    """The world-space shift of each vertex of (P, N) towards where the photos have its features: the flow at its projection in each view
    it faces, in the weights ``facing`` (no weight below the first, full above the second).  ``vertical`` is the share of the vertical flow kept: where
    a collar and the chest below it are offered opposite vertical shifts the surface between them is squeezed into a crease, so by default only the sideways
    shift is applied.  Vertices facing neither view are not moved."""
    total = np.zeros_like(P); weight = np.zeros(len(P))
    for name, v in views.items():
        fl = flows[name]; xy = v.project(P); w = np.clip(((N @ v.dvec) - facing[0]) / (facing[1] - facing[0]), 0, 1)
        d = np.stack([ndi.map_coordinates(fl[..., i], [xy[:, 1], xy[:, 0]], order=1, mode='nearest') for i in range(2)], 1) / v.camera[0]
        sgn = 1.0 if name == 'front' else -1.0
        shift = np.zeros_like(P); shift[:, 0] = sgn * d[:, 0]; shift[:, 1] = -vertical * d[:, 1]
        total += w[:, None] * shift; weight += w
    return total / np.maximum(weight, 1.0)[:, None]

def unfold(P, F, shift, turn=0.5, rounds=40):
    """``shift`` with the vertices of every face whose normal turns by more than ``arccos(turn)`` pulled back towards zero until none does."""
    import surface
    def normals(Q):
        n = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]]); return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    n0 = normals(P); A = surface.adjacency(F, len(P)); deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]; shift = shift.copy()
    for _ in range(rounds):
        bad = (n0 * normals(P + shift)).sum(1) < turn
        if not bad.any(): break
        hit = np.zeros(len(P), bool); hit[F[bad].ravel()] = True
        shift[hit] = 0.5 * shift[hit] + 0.5 * ((A @ shift) / deg)[hit] * 0.6
    return shift

def register_shell(src, faces, P, F, sheet, limit=0.05, relax=6, passes=3):
    """``P`` (welded vertices of the faces ``faces`` of the trimesh ``src``, triangles ``F`` in the faces' order) moved to where the photographs of ``sheet`` have its features.

    ``src`` supplies the colour texture the offsets are measured with.  One pass under-corrects a large offset, so the scan is rendered again from the
    moved vertices and the remaining offset applied, ``passes`` times.  Within a pass the shifts are averaged over each vertex's neighbours ``relax``
    times and over all passes a vertex moves at most ``limit`` (the scan's units) and no face turns by more than 60 degrees from where it began.  Returns the moved vertices."""
    import photo, surface
    views, pix = photo.load_views(P, F, sheet)
    tex = np.asarray(src.visual.material.baseColorTexture.convert('RGB')); fs = np.asarray(src.faces)[faces]
    uv = src.visual.uv[fs] * np.array([1.0, -1.0]) + np.array([0.0, 1.0])          # the texture's rows run down, trimesh's v up
    shot = classes(pix); A = surface.adjacency(F, len(P)); deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]; moved = P.copy()
    for _ in range(passes):
        flows = {name: flow(classes(render_albedo(v, moved, F, uv, tex, pix)[0]), shot) for name, v in views.items()}
        shift = vertex_shift(views, flows, moved, surface.vertex_normals(moved, F))
        for _ in range(relax): shift = 0.5 * shift + 0.5 * (A @ shift) / deg
        step = unfold(P, F, moved + shift - P); length = np.linalg.norm(step, axis=1, keepdims=True)
        moved = P + step * np.minimum(1.0, limit / np.maximum(length, 1e-12))
    return moved
