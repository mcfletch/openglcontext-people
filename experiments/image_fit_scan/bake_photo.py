"""Project the photo (front and back) onto the scanned clothes' UV layout, keeping the scan's own texture where no view sees."""
import sys, time, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import lib

W, H = 1216, 832
PHOTO = np.asarray(Image.open('easy.png').convert('RGB'), np.float32)
SCALE_CX = {'front': 304.0, 'back': 912.0}

def labels():
    """0 background, 1 skin, 2 hair, 3 clothing: from the FLUX flat-colour maps of the two halves."""
    out = np.zeros((H, W), np.uint8)
    for name, x0 in (('s_front_1.png', 0), ('s_back_1.png', 608)):
        s = np.asarray(Image.open(name).convert('RGB'), np.float32)
        pal = {0: (255, 255, 255), 1: (0, 255, 255), 2: (110, 75, 20), 3: None}
        d_bg = np.linalg.norm(s - 255, axis=2); d_skin = np.linalg.norm(s - np.array([0, 255, 255]), axis=2); d_hair = np.linalg.norm(s - np.array([110, 75, 20]), axis=2)
        line = s.max(2) < 70
        lab = np.full(s.shape[:2], 3, np.uint8)
        lab[d_bg < 90] = 0; lab[d_skin < 110] = 1; lab[(d_hair < 60)] = 2
        lab[line] = 255                                                     # outline pixels take the nearest label
        _, (iy, ix) = ndi.distance_transform_edt(lab == 255, return_indices=True)
        lab = lab[iy, ix]
        out[:, x0:x0 + 608] = lab
    return out

def camera(view, scale, ground):
    cx = SCALE_CX[view]; sgn = 1.0 if view == 'front' else -1.0
    def project(P): return np.stack([cx + scale * sgn * P[:, 0], ground - scale * P[:, 1]], 1)
    def depth(P): return sgn * P[:, 2]
    return project, depth, sgn

def figure_scale(f, top_px=22, ground_px=812):
    top = max(p.rest_positions[:, 1].max() for p in f.parts if p.name == 'body' or p.name.startswith('hair'))
    floor = min(p.rest_positions[:, 1].min() for p in f.parts)
    scale = (ground_px - top_px) / (top - floor); return scale, ground_px + floor * scale


def zbuffer(parts, project, depth):
    """Depth (larger is nearer the camera) of the nearest surface at each pixel, by interpolating each triangle."""
    Z = np.full((H, W), -1e9, np.float32)
    for p in parts:
        P = p.rest_positions.astype(float); q = project(P); z = depth(P)
        tq = q[p.triangles]; tz = z[p.triangles]
        x0 = np.floor(tq[:, :, 0].min(1)).astype(int); x1 = np.ceil(tq[:, :, 0].max(1)).astype(int)
        y0 = np.floor(tq[:, :, 1].min(1)).astype(int); y1 = np.ceil(tq[:, :, 1].max(1)).astype(int)
        for k in range(len(tq)):
            xa, xb, ya, yb = max(x0[k], 0), min(x1[k], W - 1), max(y0[k], 0), min(y1[k], H - 1)
            if xb < xa or yb < ya: continue
            a, b, c = tq[k]; d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(d) < 1e-9: continue
            xs, ys = np.meshgrid(np.arange(xa, xb + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
            l1 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / d; l2 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / d; l3 = 1 - l1 - l2
            inside = (l1 >= -0.02) & (l2 >= -0.02) & (l3 >= -0.02)
            zz = l1 * tz[k, 0] + l2 * tz[k, 1] + l3 * tz[k, 2]
            sub = Z[ya:yb + 1, xa:xb + 1]; upd = inside & (zz > sub); sub[upd] = zz[upd]
    return Z

def bake_part(f, part_name, T=2048, allowed=(3,), base=None, min_facing=0.1):
    lab = labels(); scale, ground = figure_scale(f)
    parts = [p for p in f.parts if p.name != 'low-poly']
    part = next(p for p in parts if p.name == part_name)
    tri_map, bary = lib.uv_raster(part.mesh.texcoords.astype(np.float64), part.triangles, T)
    ys, xs = np.nonzero(tri_map >= 0); tri = tri_map[ys, xs]; bc = bary[ys, xs]; tt = part.triangles[tri]
    Pw = (part.rest_positions[tt] * bc[:, :, None]).sum(1)
    e1 = part.rest_positions[part.triangles[:, 1]] - part.rest_positions[part.triangles[:, 0]]
    e2 = part.rest_positions[part.triangles[:, 2]] - part.rest_positions[part.triangles[:, 0]]
    nrm = np.cross(e1, e2); nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    acc = np.zeros((T, T, 3), np.float32); wsum = np.zeros((T, T), np.float32)
    for view in ('front', 'back'):
        project, depth, sgn = camera(view, scale, ground)
        Z = zbuffer(parts, project, depth)
        pos = project(Pw); px = np.clip(np.round(pos[:, 0]).astype(int), 0, W - 1); py = np.clip(np.round(pos[:, 1]).astype(int), 0, H - 1)
        zt = depth(Pw); seen = zt >= Z[py, px] - 0.006
        d = np.array([0, 0, sgn]); facing = np.abs(nrm[tri] @ d)
        ok_label = np.zeros(len(tri), bool)
        for c in allowed: ok_label |= ndi.binary_erosion(lab == c, iterations=3)[py, px]
        ok = seen & ok_label & (facing > min_facing)
        col = lib_bilinear(PHOTO, pos[ok]); w = (facing[ok] ** 2).astype(np.float32)
        np.add.at(acc, (ys[ok], xs[ok]), col * w[:, None]); np.add.at(wsum, (ys[ok], xs[ok]), w)
        print(view, 'texels seen: %.0f%%' % (100 * (wsum > 0).sum() / len(tri) if False else 100 * ok.mean()), flush=True)
    return acc, wsum, tri_map

def lib_bilinear(img, xy):
    x = np.clip(xy[:, 0] - 0.5, 0, img.shape[1] - 1.001); y = np.clip(xy[:, 1] - 0.5, 0, img.shape[0] - 1.001)
    return np.stack([ndi.map_coordinates(img[:, :, k], [y, x], order=1) for k in range(3)], 1)

FILL_SIGMA = 14.0

def compose(acc, wsum, tri_map, base, saturate=0.35, detail=0.5):
    """The photo where views saw the texel; elsewhere the photo's nearest colours with the scan texture's fine detail on top."""
    T = acc.shape[0]
    seen = wsum > 0
    photo = np.where(seen[:, :, None], acc / np.maximum(wsum, 1e-9)[:, :, None], 0)
    sm = ndi.gaussian_filter(seen.astype(np.float32), FILL_SIGMA)
    filled = np.stack([ndi.gaussian_filter(photo[:, :, k], FILL_SIGMA) for k in range(3)], 2) / np.maximum(sm, 1e-4)[:, :, None]
    _, (iy, ix) = ndi.distance_transform_edt(sm < 0.02, return_indices=True)    # beyond the blur's reach, the nearest value
    filled = filled[iy, ix]
    b = np.asarray(base.resize((T, T), Image.LANCZOS).convert('RGB'), np.float32)
    fine = b - np.stack([ndi.gaussian_filter(b[:, :, k], 5.0) for k in range(3)], 2)
    w = ndi.gaussian_filter(np.clip(wsum / saturate, 0, 1), 1.0) * seen
    out = w[:, :, None] * photo + (1 - w[:, :, None]) * (filled + detail * fine)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), 'RGB'), w

if __name__ == '__main__':
    from build import build as build_figure
    f, Cn, (macros, details) = build_figure(sys.argv[1])
    part = next(p for p in f.parts if p.name == 'scanned')
    t0 = time.time(); acc, wsum, tri_map = bake_part(f, 'scanned'); print('baked in %.0fs' % (time.time() - t0))
    tex, w = compose(acc, wsum, tri_map, part.garment.texture)
    tex.save(sys.argv[2] + '_cloth.png'); print('photo share of layout: %.0f%%' % (100 * (w[tri_map >= 0] > 0.5).mean()))
    Image.fromarray((w * 255).astype(np.uint8)).save(sys.argv[2] + '_weight.png')
    from dataclasses import replace
    from opengl_people.export import export_glb
    part.garment = replace(part.garment, texture=tex)
    import build as _b
    skin = _b.cover(f, _b.skin_of(f, macros), Cn, tex)
    open(sys.argv[2] + '.glb', 'wb').write(export_glb(f, skin, clips=['Idle_Loop', 'Walk_Loop'])); print('wrote', sys.argv[2])
