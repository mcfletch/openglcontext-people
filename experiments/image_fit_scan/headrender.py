"""Orthographic front render of a figure's head with texture sampling and simple shading; keeps the triangle buffers."""
import numpy as np
from PIL import Image

def render_head(f, textures, scale=2800.0, size=(700, 760), y_min=None, centre=None, light=(0.3, 0.5, 0.8)):
    body = next(p for p in f.parts if p.name == 'body')
    top = body.rest_positions[:, 1].max(); y_min = top - 0.34 if y_min is None else y_min
    Pb = body.rest_positions.astype(float)
    if centre is None:
        sel = Pb[:, 1] > top - 0.20; centre = np.array([Pb[sel, 0].mean(), top - 0.10])
    W, H = size; img = np.zeros((H, W, 3), np.float32); Z = np.full((H, W), -1e9, np.float32)
    tri_id = -np.ones((H, W), np.int32); bary = np.zeros((H, W, 3), np.float32); part_id = -np.ones((H, W), np.int32)
    L = np.array(light) / np.linalg.norm(light)
    for pi, p in enumerate(f.parts):
        if p.name not in ('body', 'low-poly') and not p.name.startswith('hair'): continue
        P = p.rest_positions.astype(float); N = p.rest_normals.astype(float)
        keep = np.nonzero((P[p.triangles][:, :, 1] > y_min).all(1))[0]
        q = np.stack([W / 2 + scale * (P[:, 0] - centre[0]), H / 2 - scale * (P[:, 1] - centre[1])], 1); z = P[:, 2]
        tex = textures.get(p.name)
        arr = np.asarray(tex.convert('RGB'), np.float32) if tex is not None else None
        for k in keep:
            t = p.triangles[k]; tq = q[t]; tz = z[t]
            xa, xb = max(int(np.floor(tq[:, 0].min())), 0), min(int(np.ceil(tq[:, 0].max())), W - 1)
            ya, yb = max(int(np.floor(tq[:, 1].min())), 0), min(int(np.ceil(tq[:, 1].max())), H - 1)
            if xb < xa or yb < ya: continue
            a, b, c = tq; d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(d) < 1e-9: continue
            xs, ys = np.meshgrid(np.arange(xa, xb + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
            l1 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / d; l2 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / d; l3 = 1 - l1 - l2
            inside = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
            zz = l1 * tz[0] + l2 * tz[1] + l3 * tz[2]
            sub = Z[ya:yb + 1, xa:xb + 1]; upd = inside & (zz > sub)
            if not upd.any(): continue
            sub[upd] = zz[upd]
            tri_id[ya:yb + 1, xa:xb + 1][upd] = k; part_id[ya:yb + 1, xa:xb + 1][upd] = pi
            bary[ya:yb + 1, xa:xb + 1][upd] = np.stack([l1, l2, l3], -1)[upd]
    # shade
    for pi, p in enumerate(f.parts):
        m = part_id == pi
        if not m.any(): continue
        ys, xs = np.nonzero(m); k = tri_id[ys, xs]; bc = bary[ys, xs]; tt = p.triangles[k]
        n = (p.rest_normals[tt].astype(float) * bc[:, :, None]).sum(1); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        shade = 0.55 + 0.45 * np.clip(n @ L, 0, 1)
        tex = textures.get(p.name)
        if tex is not None and p.name == 'body':
            T = tex.width; uv = (p.mesh.texcoords[tt].astype(float) * bc[:, :, None]).sum(1)
            px = np.clip((uv[:, 0] * T).astype(int), 0, T - 1); py = np.clip(((1 - uv[:, 1]) * T).astype(int), 0, T - 1)
            col = np.asarray(tex.convert('RGB'), np.float32)[py, px]
        elif p.name.startswith('hair'): col = np.tile([140, 55, 30], (len(ys), 1)).astype(np.float32)
        else: col = np.tile([235, 235, 235], (len(ys), 1)).astype(np.float32)
        img[ys, xs] = col * shade[:, None]
    bg = np.array([190, 190, 198], np.float32); img[Z < -1e8] = bg
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)), dict(tri=tri_id, bary=bary, part=part_id, scale=scale, centre=centre, size=size, Z=Z)
