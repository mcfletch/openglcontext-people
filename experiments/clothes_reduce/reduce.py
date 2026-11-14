"""Reduce a scanned garment to a triangle budget: outer layer, registered to the photographs, small holes closed, simplified, re-unwrapped, colour baked.

    python reduce.py scan.glb BUDGET OUT_BASE [REPORT_DIR] [--sheet PHOTOS.png]

PHOTOS.png is the front and back views of the garment alone (``register.py``); without it the surface is not moved.  Writes OUT_BASE.png (colour atlas) and OUT_BASE_mesh.npz (Q, F, uv, N) in the form photo_bake.py and pack.py read.
"""
import os, sys, numpy as np, trimesh, xatlas
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from opengl_decimate import simplify, SimplifyOptions
import glview, shell, mesh, check, register

HOLE_DIAMETER, HOLE_CHARACTER = 0.11, 0.45          # in the scan's units (model height is about 1)

def close_holes(P, F, verbose=True):
    """``F`` with each small hole in the surface (not the open end of a tube) closed; returns the faces and the count closed."""
    patches = []
    for loop in mesh.boundary_loops(F):
        per, dia = mesh.loop_size(P, loop)
        if dia < HOLE_DIAMETER and mesh.loop_character(P, F, loop) > HOLE_CHARACTER: patches.append(mesh.fill_loop(P, loop))
    if verbose: print('holes closed:', len(patches))
    return (np.concatenate([F] + patches) if patches else F), len(patches)

def feature_vertices(src, first, inverse, used):
    """Welded vertices that are mostly metal or leather in the scan's atlas: blades, hilts, belts and straps."""
    tex = np.asarray(src.visual.material.baseColorTexture.convert('RGB'), float) / 255; H, W = tex.shape[:2]; uv = src.visual.uv
    col = tex[np.clip(((1 - uv[:, 1]) * H).astype(int), 0, H - 1), np.clip((uv[:, 0] * W).astype(int), 0, W - 1)]
    top, low = col.max(1), col.min(1); sat = (top - low) / np.maximum(top, 1e-3); lum = col @ [.3, .59, .11]
    feat = ((lum > 0.35) & (sat < 0.25)) | ((col[:, 0] > col[:, 1]) & (col[:, 1] >= col[:, 2]) & (sat > 0.4) & (lum > 0.12))
    share = np.zeros(len(first)); np.add.at(share, inverse, feat); share /= np.bincount(inverse)
    return share[used] > 0.5

def reduce_scan(path, budget, report=None, protect=1.0, sheet=None):
    src = trimesh.load(path, force='mesh', process=False)
    P0, F0 = np.asarray(src.vertices, float), np.asarray(src.faces)
    ref = check.Reference(P0, F0)
    keep, _, _ = shell.outer_shell(ref.viewer, P0, F0)
    key = np.round(P0 / 1e-5).astype(np.int64); _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True); inverse = inverse.ravel()
    F1 = inverse[F0[keep]]; used = np.unique(F1); remap = -np.ones(len(first), np.int64); remap[used] = np.arange(len(used))
    P, F = P0[first][used], remap[F1]; print('outer shell: %d of %d faces' % (keep.sum(), len(F0)))
    features = feature_vertices(src, first, inverse, used)
    if sheet: P = register.register_shell(src, keep, P, F, sheet)
    F, _ = close_holes(P, F)
    if report: print('shell     ', check.summary(ref.compare(P, F, os.path.join(report, 'check_shell.png'))))
    def run(P, F, target, locked=None):
        r = simplify({'POSITION': P.astype(np.float32)}, F.astype(np.uint32).ravel(), SimplifyOptions(
            target_count=target, weld_tolerance=1e-5, boundary_weight=2.0, recompute_normals=True, locked=locked))
        return np.asarray(r.attributes['POSITION'], np.float64), np.asarray(r.indices).reshape(-1, 3).astype(np.int64)
    # the plain regions are reduced first with blades, hilts and belts held, so those are what the final reduction spends triangles on
    Q, G = run(P, F, int(budget * protect), np.nonzero(features)[0].tolist()) if protect > 1 else (P, F)
    Q, G = run(Q, G, budget)
    print('reduced: %d vertices, %d triangles' % (len(Q), len(G)))
    if report: print('reduced   ', check.summary(ref.compare(Q, G, os.path.join(report, 'check_reduced.png'))))
    return src, ref, Q, G

def unwrap_and_bake(src, Q, G, out, size=1024):
    vm, idx, uv = xatlas.parametrize(Q.astype(np.float32), G.astype(np.uint32))
    uv = uv.copy(); uv[:, 1] = 1.0 - uv[:, 1]                       # glTF's v runs down the picture
    Q2, F2 = Q[vm], idx.astype(np.int64)
    fn = np.cross(Q2[F2[:, 1]] - Q2[F2[:, 0]], Q2[F2[:, 2]] - Q2[F2[:, 0]]); vn = np.zeros_like(Q2)
    for k in range(3): np.add.at(vn, F2[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    px = uv * size; pos = np.zeros((size, size, 3)); cov = np.zeros((size, size), bool)
    for f in F2:
        p = px[f]; x0, x1 = int(np.floor(p[:, 0].min())), int(np.ceil(p[:, 0].max())); y0, y1 = int(np.floor(p[:, 1].min())), int(np.ceil(p[:, 1].max()))
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
        d = (p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1])
        if abs(d) < 1e-12: continue
        a = ((p[1, 1] - p[2, 1]) * (gx - p[2, 0]) + (p[2, 0] - p[1, 0]) * (gy - p[2, 1])) / d
        b = ((p[2, 1] - p[0, 1]) * (gx - p[2, 0]) + (p[0, 0] - p[2, 0]) * (gy - p[2, 1])) / d
        c = 1 - a - b; ok = (a >= -.02) & (b >= -.02) & (c >= -.02)
        ys, xs = (gy[ok] - .5).astype(int), (gx[ok] - .5).astype(int); m = (ys >= 0) & (ys < size) & (xs >= 0) & (xs < size)
        A, B, C = a[ok][m], b[ok][m], c[ok][m]; ys, xs = ys[m], xs[m]
        pos[ys, xs] = A[:, None] * Q2[f[0]] + B[:, None] * Q2[f[1]] + C[:, None] * Q2[f[2]]; cov[ys, xs] = True
    ys, xs = np.nonzero(cov); pts = pos[ys, xs]
    tex = np.asarray(src.visual.material.baseColorTexture.convert('RGB')); H, W = tex.shape[:2]
    rng = np.random.default_rng(0); per = 40; fid = np.repeat(np.arange(len(src.faces)), per)
    r1, r2 = rng.random(len(fid)), rng.random(len(fid)); flip = r1 + r2 > 1; r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    sb = np.column_stack([1 - r1 - r2, r1, r2]); sp = (src.triangles[fid] * sb[:, :, None]).sum(1)
    _, near = cKDTree(sp).query(pts); tri = fid[near]; bary = sb[near]
    suv = (src.visual.uv[src.faces[tri]] * bary[:, :, None]).sum(1)
    img = np.zeros((size, size, 3), np.uint8)
    img[ys, xs] = tex[np.clip(((1 - suv[:, 1]) * H).astype(int), 0, H - 1), np.clip((suv[:, 0] * W).astype(int), 0, W - 1)]
    _, (iy, ix) = ndi.distance_transform_edt(~cov, return_indices=True); img = img[iy, ix]
    Image.fromarray(img).save(out + '.png'); np.savez(out + '_mesh.npz', Q=Q2, F=F2, uv=uv, N=vn)

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('scan'); ap.add_argument('budget', type=int); ap.add_argument('out'); ap.add_argument('report', nargs='?')
    ap.add_argument('--protect', type=float, default=1.0, help='stage-one size as a multiple of the budget, with feature vertices held; 1 for none'); ap.add_argument('--sheet', help='front and back photographs of the garment alone, which the scan is registered to before it is reduced')
    a = ap.parse_args()
    src, ref, Q, G = reduce_scan(a.scan, a.budget, a.report, protect=a.protect, sheet=a.sheet)
    unwrap_and_bake(src, Q, G, a.out)
    print('done', a.out)
