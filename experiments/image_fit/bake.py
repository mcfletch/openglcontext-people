"""Project the FLUX views onto the fitted figure's own UV layouts.

python bake.py fit.npz out_prefix : writes <prefix>.glb (bind pose, textured from the images) and the textures.
"""
import sys, time, numpy as np
from dataclasses import replace
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from fit2 import *
from openglcontext_people.export import export_glb

IMAGES = {'front': '../keeper.png', 'back': '../keeper.png', 'q': 'user_ref.png', 's': 'side1.png'}
ALLOWED = {'body': {1}, 'apron-xwaist': {3, 4}, 'apron-xwaist-straps': {3, 4, 2}, 'elvs_crude_t-shirt_male': {3, 4},
           'elvs_male_shirt_untucked_bd1': {2, 3}, 'toigo_wool_pants': {5}, 'shoes02': {6, 5}}
SIZE = {'body': 2048}
PICS = {v: np.asarray(Image.open(p).convert('RGB'), np.float32) for v, p in IMAGES.items()}
ERODED = {v: {c: ndi.binary_erosion(LABELS[v] == c, iterations=3) for c in range(1, 7)} for v in LABELS}

def uv_raster(uv, tris, T):
    """(T,T) triangle index (-1 outside) and barycentrics for texels of the UV layout; pixel y = (1 - v) * T."""
    tri_map = -np.ones((T, T), np.int32); bary = np.zeros((T, T, 3), np.float32)
    p = np.stack([uv[:, 0] * T, (1.0 - uv[:, 1]) * T], 1)
    for i, t in enumerate(tris):
        a, b, c = p[t]
        x0, x1 = int(np.floor(min(a[0], b[0], c[0]))), int(np.ceil(max(a[0], b[0], c[0])))
        y0, y1 = int(np.floor(min(a[1], b[1], c[1]))), int(np.ceil(max(a[1], b[1], c[1])))
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, T - 1), min(y1, T - 1)
        if x1 < x0 or y1 < y0: continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12: continue
        l1 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / d
        l2 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / d
        l3 = 1 - l1 - l2
        inside = (l1 >= -1e-4) & (l2 >= -1e-4) & (l3 >= -1e-4)
        sub = tri_map[y0:y1 + 1, x0:x1 + 1]; free = inside & (sub < 0)
        sub[free] = i
        bary[y0:y1 + 1, x0:x1 + 1][free] = np.stack([l1, l2, l3], -1)[free]
    return tri_map, bary

def bilinear(img, xy):
    x = np.clip(xy[:, 0] - 0.5, 0, img.shape[1] - 1.001); y = np.clip(xy[:, 1] - 0.5, 0, img.shape[0] - 1.001)
    return np.stack([ndi.map_coordinates(img[:, :, k], [y, x], order=1) for k in range(3)], 1)

def bake(m):
    parts0 = m.skin('fb', m.block['fb'])[0]
    layout = {}
    for part, _ in parts0:
        if part.name == 'low-poly': continue
        T = SIZE.get(part.name, 1024); t0 = time.time()
        tri_map, bary = uv_raster(part.mesh.texcoords.astype(np.float64), part.triangles, T)
        layout[part.name] = (T, tri_map, bary)
        print('uv', part.name, T, 'coverage %.2f' % (tri_map >= 0).mean(), '%.1fs' % (time.time() - t0), flush=True)
    acc = {n: (np.zeros((T, T, 3), np.float32), np.zeros((T, T), np.float32)) for n, (T, _, _) in layout.items()}
    for g, vec in m.block.items():
        parts, P, J = m.skin(g, vec); cams = m.cams_of(g, vec)
        for view in GROUPS[g]:
            cam = cams[view]; d = np.array([-np.sin(cam.yaw), 0.0, np.cos(cam.yaw)])
            # which triangle is visible at each pixel: painter's order, far first, triangle ids as colours
            tris = []; base = 0; info = {}
            for part, Q in parts:
                q = cam.project(Q); z = cam.depth(Q)
                for k, t in enumerate(part.triangles):
                    tris.append((z[t].mean() + (0.02 if part.name != 'body' else 0), base + k, [tuple(q[i]) for i in t]))
                info[part.name] = (base, q, Q); base += len(part.triangles)
            img = Image.new('RGB', (W, H), (0, 0, 0)); dr = ImageDraw.Draw(img)
            for _, ident, poly in sorted(tris, key=lambda a: a[0]):
                n = ident + 1; dr.polygon(poly, fill=(n & 255, (n >> 8) & 255, n >> 16))
            arr = np.asarray(img).astype(np.int64); ids = arr[:, :, 0] | (arr[:, :, 1] << 8) | (arr[:, :, 2] << 16)
            for part, Q in parts:
                if part.name not in layout: continue
                T, tri_map, bary = layout[part.name]; b0, q, Qp = info[part.name]
                tt = part.triangles
                v0, v1, v2 = Qp[tt[:, 0]], Qp[tt[:, 1]], Qp[tt[:, 2]]
                nrm = np.cross(v1 - v0, v2 - v0)
                r0, r1, r2 = (part.rest_positions[tt[:, i]] for i in range(3))
                rest_n = np.cross(r1 - r0, r2 - r0); vn = part.rest_normals[tt].mean(1)
                nrm *= np.sign(np.einsum('ij,ij->i', rest_n, vn) + 1e-12)[:, None]
                nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
                facing_tri = nrm @ d
                ys, xs = np.nonzero(tri_map >= 0); tri = tri_map[ys, xs]; bc = bary[ys, xs]
                pos = q[tt[tri, 0]] * bc[:, :1] + q[tt[tri, 1]] * bc[:, 1:2] + q[tt[tri, 2]] * bc[:, 2:3]
                px = np.clip(np.round(pos[:, 0]).astype(int), 0, W - 1); py = np.clip(np.round(pos[:, 1]).astype(int), 0, H - 1)
                want = b0 + tri + 1
                seen = np.zeros(len(tri), bool)
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        seen |= ids[np.clip(py + dy, 0, H - 1), np.clip(px + dx, 0, W - 1)] == want
                f = facing_tri[tri]
                gate = np.zeros(len(tri), bool)
                for c in ALLOWED.get(part.name, set()): gate |= ERODED[view][c][py, px]
                ok = seen & (f > 0.12) & gate
                col = bilinear(PICS[view], pos[ok]); w = (f[ok] ** 2).astype(np.float32)
                a, wsum = acc[part.name]
                np.add.at(a, (ys[ok], xs[ok]), col * w[:, None]); np.add.at(wsum, (ys[ok], xs[ok]), w)
            print('view', view, 'done', flush=True)
    out = {}
    for name, (a, wsum) in acc.items():
        T = layout[name][0]
        have = wsum > 0
        if not have.any(): continue
        tex = np.zeros_like(a); tex[have] = a[have] / wsum[have][:, None]
        covered = (layout[name][1] >= 0)
        print(name, 'texels seen %.0f%% of the layout' % (100 * (have & covered).sum() / covered.sum()))
        # fill what no view saw (and the gutter around the islands) from the nearest seen texel
        _, (iy, ix) = ndi.distance_transform_edt(~have, return_indices=True)
        tex = tex[iy, ix]
        out[name] = Image.fromarray(np.clip(tex, 0, 255).astype(np.uint8), 'RGB')
    return out

if __name__ == '__main__':
    m = Multi(); m.load(sys.argv[1] + '.npz'); m.apply_shape(m.shape)
    tex = bake(m)
    for n, im in tex.items(): im.save('%s_%s.png' % (sys.argv[2], n))
    for part in m.f.parts:
        if part.name == 'body': continue
        if part.name in tex: part.garment = replace(part.garment, texture=tex[part.name], colour=(1.0, 1.0, 1.0), transparent=False)
    data = export_glb(m.f, tex['body'], clips=['Idle_Loop'])
    open(sys.argv[2] + '.glb', 'wb').write(data); print('wrote', sys.argv[2] + '.glb', len(data) // 1024, 'KiB')
