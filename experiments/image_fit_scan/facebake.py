"""Warp a portrait onto the MakeHuman head: face landmarks on the portrait and on a render of the head give a
thin-plate warp; head texels inside the face oval take the portrait's colour through it."""
import json, sys, numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.interpolate import RBFInterpolator
from PIL import ImageDraw
import lib, headrender

OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

def polygon_mask(poly, size):
    m = Image.new('L', size, 0); ImageDraw.Draw(m).polygon([tuple(p) for p in poly], fill=255); return np.asarray(m) > 0

def bilinear(img, xy):
    x = np.clip(xy[:, 0] - 0.5, 0, img.shape[1] - 1.001); y = np.clip(xy[:, 1] - 0.5, 0, img.shape[0] - 1.001)
    return np.stack([ndi.map_coordinates(img[:, :, k], [y, x], order=1) for k in range(3)], 1)

def bake_face(f, skin, portrait, lm_portrait, lm_model, info, feather=14.0, t_head=0.30):
    body = next(p for p in f.parts if p.name == 'body')
    T = skin.width; Pv = body.rest_positions.astype(float)
    top = Pv[:, 1].max()
    tri_map, bary = lib.uv_raster(body.mesh.texcoords.astype(np.float64), body.triangles, T)
    ys, xs = np.nonzero(tri_map >= 0); tri = tri_map[ys, xs]; tt = body.triangles[tri]
    inhead = (Pv[tt][:, :, 1] > top - t_head).all(1); ys, xs, tri, tt = ys[inhead], xs[inhead], tri[inhead], tt[inhead]
    bc = bary[ys, xs]; P = (Pv[tt] * bc[:, :, None]).sum(1)
    N = (body.rest_normals[tt].astype(float) * bc[:, :, None]).sum(1); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    W, H = info['size']; sc = info['scale']; cx, cy = info['centre']
    q = np.stack([W / 2 + sc * (P[:, 0] - cx), H / 2 - sc * (P[:, 1] - cy)], 1)
    qi = np.clip(np.round(q).astype(int), 0, [W - 1, H - 1])
    visible = (P[:, 2] >= info['Z'][qi[:, 1], qi[:, 0]] - 0.012) & (info['part'][qi[:, 1], qi[:, 0]] == info['body_index'])
    # the face oval on the model render, as a feathered mask
    oval = np.array([lm_model[i][:2] for i in OVAL])
    inside = polygon_mask(oval, (W, H))
    depth_in = ndi.distance_transform_edt(inside)
    w = np.clip(depth_in[qi[:, 1], qi[:, 0]] / feather, 0, 1) * np.clip(N[:, 2], 0, 1) ** 1.5 * visible
    use = w > 0.01
    src = np.array([lm_model[i][:2] for i in range(468)]); dst = np.array([lm_portrait[i][:2] for i in range(468)])
    warp = RBFInterpolator(src, dst, kernel='thin_plate_spline', smoothing=2.0)
    pp = warp(q[use])
    col = bilinear(np.asarray(portrait.convert('RGB'), np.float32), pp)
    img = np.asarray(skin.convert('RGB'), np.float32).copy()
    y_, x_ = ys[use], xs[use]; ww = w[use][:, None]
    img[y_, x_] = img[y_, x_] * (1 - ww) + col * ww
    print('face texels painted: %d (%.1f%% of the head texels)' % (use.sum(), 100 * use.mean()))
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), 'RGB')

def portrait_skin_colour(portrait, lm):
    """Median colour of the portrait's cheeks and forehead: inside the oval, below the hairline and above the lips."""
    a = np.asarray(portrait.convert('RGB'), np.float32); H, W = a.shape[:2]
    m = polygon_mask(np.array([lm[i][:2] for i in OVAL]), (W, H))
    m = ndi.binary_erosion(m, iterations=int(0.04 * W)); return np.median(a[m], axis=0) / 255.0
