"""Hair from the rear portrait: a braid swept over the cloth's back, textured with the portrait's braid; the back of the head painted."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import lib
import char

def hair_mask(img):
    a = np.asarray(img.convert('RGB'), np.float32); r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = np.maximum(np.maximum(r, g), b); mn = np.minimum(np.minimum(r, g), b); sat = (mx - mn) / np.maximum(mx, 1)
    return (r >= g) & (g >= b) & (sat > 0.45) & (mx > 45)            # hair is strongly saturated red-brown; skin and fur are not

def braid_strip(rear, tie_row=None, strip=(96, 512)):
    """The braid straightened: rows from its root to the tip, columns across its width, with the centreline and half-widths in pixels."""
    mask = hair_mask(rear); H, W = mask.shape
    # the braid is the hair mask's central column below the head: follow it row by row from the tie upwards
    cols = np.nonzero(mask.any(0))[0]
    rows = np.nonzero(mask.sum(1) > 4)[0]; top, bottom = rows.min(), rows.max()
    centre = np.zeros(H); half = np.zeros(H); ok = np.zeros(H, bool)
    prev = W / 2
    for y in range(top, bottom + 1):
        xs = np.nonzero(mask[y])[0]
        if len(xs) < 4: continue
        # the connected run nearest the previous centre
        runs = np.split(xs, np.nonzero(np.diff(xs) > 3)[0] + 1)
        run = min(runs, key=lambda r: abs(r.mean() - prev))
        if abs(run.mean() - prev) > 60 and ok.any(): continue
        centre[y], half[y], ok[y] = run.mean(), (run.max() - run.min()) / 2 + 1, True; prev = centre[y]
    return mask, centre, half, ok, top, bottom

if __name__ == '__main__':
    rear = Image.open('rear_2.png').convert('RGB')
    mask, centre, half, ok, top, bottom = braid_strip(rear)
    print('hair rows', top, bottom, 'braid half width median', np.median(half[ok]))
    Image.fromarray((mask * 255).astype(np.uint8)).save('rear_mask.png')

def rear_scale(f, mask, y_band=(0.09, 0.12)):
    """Pixels per metre of the rear portrait, from the width of the hair at ear level against the model's head."""
    body = next(p for p in f.parts if p.name == 'body'); P = body.rest_positions.astype(float); top = P[:, 1].max()
    sel = (P[:, 1] > top - y_band[1]) & (P[:, 1] < top - y_band[0]); width_m = np.ptp(P[sel, 0])
    rows = np.nonzero(mask.sum(1) > 4)[0]; r0 = rows.min()
    # row of the portrait that is ear level: the widest row in the upper head
    widths = np.array([np.ptp(np.nonzero(mask[y])[0]) if mask[y].sum() > 4 else 0 for y in range(mask.shape[0])])
    ear = r0 + int(np.argmax(widths[r0:r0 + 360])); return widths[ear] / width_m, r0, ear, top

def strip_texture(rear, centre, half, ok, root, tip, size=(128, 400)):
    """Rows root..tip of the portrait, each row's braid stretched across the strip's width."""
    a = np.asarray(rear.convert('RGB'), np.float32); Ws, Hs = size
    out = np.zeros((Hs, Ws, 3), np.float32)
    rows = np.linspace(root, tip, Hs)
    cs = np.interp(rows, np.nonzero(ok)[0], centre[ok]); hs = np.interp(rows, np.nonzero(ok)[0], half[ok])
    for i, (y, c, h) in enumerate(zip(rows, cs, hs)):
        xs = np.linspace(c - h, c + h, Ws)
        yy = np.full(Ws, y); out[i] = np.stack([ndi.map_coordinates(a[:, :, k], [yy, xs], order=1) for k in range(3)], 1)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), 'RGB')

BRAID_WIDTH = 1.3

def braid_mesh(f, Cn, T, rear, sides=8, ring_step=8, thickness=0.85):
    """Positions, triangles, uv and the texture of a braid lying along the back of the cloth."""
    mask, centre, half, ok, top_row, bottom_row = braid_strip(rear)
    s, r0, ear, top_m = rear_scale(f, mask)
    # the braid begins where it leaves the head (the first row whose run is narrow and central) and runs to the tuft's end
    narrow = np.nonzero(ok & (half < 62))[0]; root = int(max(narrow.min(), char.get('braid_root_row'))); tip = int(bottom_row)
    # the hair tie: where the half width drops sharply
    hw = ndi.uniform_filter1d(half, 9); drop = np.nonzero((hw[1:] < 0.7 * hw[:-1]) & (np.arange(1, len(hw)) > root + 100))[0]
    tie = int(drop[0]) if len(drop) else int(root + 0.7 * (tip - root))
    rows = np.arange(root, tip + 1, ring_step); n = len(rows)
    y = top_m - (rows - r0) / s
    body = next(p for p in f.parts if p.name == 'body')
    from openglcontext_people.tailoring import surface_z
    idx0 = np.nonzero(ok)[0]
    cs = ndi.gaussian_filter1d(np.interp(rows, idx0, centre[idx0]), 4); hs = ndi.gaussian_filter1d(np.interp(rows, idx0, half[idx0]), 4)
    cx = -(cs - np.median(centre[ok])) / s                      # from behind, +x is on the image's left
    flip = np.array([1.0, 1.0, -1.0])
    xy = np.c_[cx, y]                                           # the surface at the braid's own x, so that it lies on the head and neck where it swings off the spine
    zc = -surface_z(Cn * flip, T, xy)                           # the rear-most surface of the cloth and of the body there
    zb = -surface_z(body.rest_positions.astype(float) * flip, body.triangles, xy)
    zs = np.fmin(zc, zb)
    good = ~np.isnan(zs); zs = np.interp(np.arange(n), np.nonzero(good)[0], zs[good]); zs = ndi.gaussian_filter1d(zs, 2.0, mode='nearest')
    a_m = np.clip(hs / s * BRAID_WIDTH, 0.006, 0.04)                     # half width in metres
    taper = np.where(rows > tie, np.clip(1.0 - (rows - tie) / max(tip - tie, 1) * 0.85, 0.12, 1.0), 1.0)
    a_m = a_m * np.where(rows > tie, np.clip(taper * 1.2, 0.12, 1.0), 1.0)
    b_m = a_m * thickness
    ring = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    V, UV = [], []
    for i in range(n):
        c = np.array([cx[i], y[i], zs[i] + b_m[i] * 0.2])    # the surface of the tube just in front of the coat
        for th in ring:
            V.append(c + np.array([a_m[i] * np.sin(th), 0.0, -b_m[i] * np.cos(th)]))
            UV.append([0.5 - 0.5 * np.sin(th), 1.0 - i / (n - 1)])
    V = np.array(V); UV = np.array(UV, np.float32); tris = []
    for i in range(n - 1):
        for j in range(sides):
            a, b = i * sides + j, i * sides + (j + 1) % sides; c, d = (i + 1) * sides + j, (i + 1) * sides + (j + 1) % sides
            tris += [(a, c, b), (b, c, d)]
    idx = np.nonzero(ok)[0]
    cfull = np.interp(np.arange(len(centre)), idx, centre[idx]); hfull = np.interp(np.arange(len(half)), idx, half[idx])
    cfull = ndi.gaussian_filter1d(cfull, 30, mode='nearest'); hfull = ndi.gaussian_filter1d(hfull, 30, mode='nearest')
    tex = strip_texture(rear, cfull, hfull, np.ones(len(centre), bool), root, tip)
    print('braid: rows %d..%d (tie %d), %d rings, length %.2f m, half width %.3f m, %d triangles' % (root, tip, tie, n, y[0] - y[-1], np.median(a_m), len(tris)))
    return V, np.array(tris), UV, tex

def paint_head_hair(f, skin, rear, portrait, lm_portrait, lm_model, info, flat=None, t_head=0.30):
    """Head texels take the hair of the rear portrait (back-facing) and of the front portrait (through the face warp)."""
    from scipy.interpolate import RBFInterpolator
    import facebake
    body = next(p for p in f.parts if p.name == 'body'); T = skin.width
    Pv = body.rest_positions.astype(float); top = Pv[:, 1].max()
    tri_map, bary = lib.uv_raster(body.mesh.texcoords.astype(np.float64), body.triangles, T)
    ys, xs = np.nonzero(tri_map >= 0); tri = tri_map[ys, xs]; tt = body.triangles[tri]
    inhead = (Pv[tt][:, :, 1] > top - t_head).all(1); ys, xs, tri, tt = ys[inhead], xs[inhead], tri[inhead], tt[inhead]
    bc = bary[ys, xs]; P = (Pv[tt] * bc[:, :, None]).sum(1)
    N = (body.rest_normals[tt].astype(float) * bc[:, :, None]).sum(1); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    img = np.asarray(skin.convert('RGB'), np.float32).copy()
    # rear
    mask_r = ndi.binary_fill_holes(ndi.binary_closing(hair_mask(rear), iterations=7))       # shadowed strands are part of the hair
    s, r0, ear, top_m = rear_scale(f, hair_mask(rear))
    cxp = 0.5 * (np.nonzero(hair_mask(rear)[ear])[0].min() + np.nonzero(hair_mask(rear)[ear])[0].max())
    px = cxp - s * P[:, 0]; py = r0 + (top - P[:, 1]) * s
    ia = np.clip(np.round(py).astype(int), 0, rear.height - 1); ib = np.clip(np.round(px).astype(int), 0, rear.width - 1)
    eyes = [p for p in f.parts if p.name == 'low-poly' or p.garment.slot == 'eyes']; eye_y = np.concatenate([p.rest_positions for p in eyes])[:, 1].mean()
    above_mouth = np.clip((P[:, 1] - (eye_y - 0.075)) / 0.02, 0, 1)                    # hair is above the nape and the ears' lower edge
    wr = np.clip((-N[:, 2] - 0.05) / 0.4, 0, 1) * ndi.gaussian_filter(mask_r.astype(np.float32), 1.5)[ia, ib] * above_mouth
    soft = np.stack([ndi.gaussian_filter(np.asarray(rear, np.float32)[:, :, k], char.get('hair_soften')) for k in range(3)], 2) if char.get('hair_soften') else np.asarray(rear, np.float32)
    colr = facebake.bilinear(soft, np.c_[px, py])
    # the braid is its own mesh: where the sample falls on it, the head takes the plain hair colour
    _, centre_b, half_b, ok_b, _, _ = braid_strip(rear); idx_b = np.nonzero(ok_b)[0]
    cb = np.interp(py, idx_b, centre_b[idx_b]); hb = np.interp(py, idx_b, half_b[idx_b])
    on_braid = (py > 190) & (np.abs(px - cb) < 1.25 * hb)
    # front: the portrait's hair above and beside the face oval
    W, H = info['size']; sc = info['scale']; cx, cy = info['centre']
    q = np.stack([W / 2 + sc * (P[:, 0] - cx), H / 2 - sc * (P[:, 1] - cy)], 1); qi = np.clip(np.round(q).astype(int), 0, [W - 1, H - 1])
    inside = facebake.polygon_mask(np.array([lm_model[i][:2] for i in facebake.OVAL]), (W, H))
    src = np.array([lm_model[i][:2] for i in range(468)]); dst = np.array([lm_portrait[i][:2] for i in range(468)])
    use = (N[:, 2] > 0.0) & ~inside[qi[:, 1], qi[:, 0]] & (q[:, 1] < lm_model[1][1])          # above the nose: the hair at the temples and crown
    warp = RBFInterpolator(src, dst, kernel='thin_plate_spline', smoothing=2.0)
    pp = np.zeros_like(q); pp[use] = warp(q[use])
    pa = np.asarray(portrait, np.float32)
    mask_p = ndi.gaussian_filter(ndi.binary_dilation(hair_mask(portrait), iterations=2).astype(np.float32), 1.5)
    ja = np.clip(np.round(pp[:, 1]).astype(int), 0, portrait.height - 1); jb = np.clip(np.round(pp[:, 0]).astype(int), 0, portrait.width - 1)
    wf = np.where(use, np.clip(N[:, 2] / 0.4, 0, 1) * mask_p[ja, jb], 0.0)
    colf = facebake.bilinear(pa, pp)
    # a flat base of the portrait's hair colour above the hairline, under the detail
    ra = np.asarray(rear, np.float32); base_col = np.median(ra[hair_mask(rear)], axis=0)
    colr = np.where(on_braid[:, None], base_col, colr)
    wb = np.clip((P[:, 1] - (eye_y + 0.062)) / 0.015, 0, 1)
    k = wb > 0.01; img[ys[k], xs[k]] = img[ys[k], xs[k]] * (1 - wb[k, None]) + base_col * wb[k, None]
    for w, col in ((wf, colf), (wr, colr)):
        k = w > 0.01; img[ys[k], xs[k]] = img[ys[k], xs[k]] * (1 - w[k, None]) + col[k] * w[k, None]
    print('hair texels painted: front %d, rear %d' % ((wf > 0.5).sum(), (wr > 0.5).sum()))
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), 'RGB')
