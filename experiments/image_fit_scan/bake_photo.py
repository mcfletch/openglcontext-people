"""Project the photo (front and back) onto the scanned clothes' UV layout, keeping the scan's own texture where no view sees."""
import sys, time, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import lib

W, H = 1216, 832
TOLERANCE = 0.02
import os
NORMALS = os.environ.get('NORMALS', '1') == '1'
import char
PHOTO = np.asarray(Image.open(char.get('sheet')).convert('RGB'), np.float32)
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

CAM_ADJUST = {'front': (1.0, 0.0, 0.0), 'back': (1.0, 0.0, 0.0)}      # scale multiplier, dx, dy in pixels, per view

def camera(view, scale, ground):
    m, dx, dy = CAM_ADJUST[view]
    cx = SCALE_CX[view] + dx; sgn = 1.0 if view == 'front' else -1.0; scale = scale * m; ground = ground + dy
    def project(P): return np.stack([cx + scale * sgn * P[:, 0], ground - scale * P[:, 1]], 1)
    def depth(P): return sgn * P[:, 2]
    return project, depth, sgn

def silhouette(f, view, scale, ground, adjust):
    """The figure's filled silhouette in ``view`` under a camera adjustment, as a boolean image."""
    m, dx, dy = adjust; cx = SCALE_CX[view] + dx; sgn = 1.0 if view == 'front' else -1.0; sc = scale * m; gr = ground + dy
    img = Image.new('L', (W, H), 0); d = ImageDraw.Draw(img)
    for p in f.parts:
        P = p.rest_positions.astype(float); q = np.stack([cx + sc * sgn * P[:, 0], gr - sc * P[:, 1]], 1)
        for t in p.triangles: d.polygon([tuple(q[i]) for i in t], fill=255)
    return np.asarray(img) > 0

def refine_cameras(f, verbose=True):
    """Per view, the scale multiplier and offset that best overlap the figure's silhouette with the photo's."""
    lab = labels(); scale, ground = figure_scale(f)
    for view, sl in (('front', slice(0, 608)), ('back', slice(608, 1216))):
        fg = np.zeros((H, W), bool); fg[:, sl] = lab[:, sl] > 0
        # swords and belts stand out of the figure; compare against the body and cloth only
        def iou(adj):
            s = silhouette(f, view, scale, ground, adj); s2 = np.zeros_like(s); s2[:, sl] = s[:, sl]
            return (s2 & fg).sum() / max((s2 | fg).sum(), 1)
        best = (1.0, 0.0, 0.0); best_v = iou(best)
        for step_s, step_p in ((0.02, 8), (0.01, 4), (0.005, 2), (0.0025, 1)):
            improved = True
            while improved:
                improved = False
                for ds in (-step_s, 0, step_s):
                    for dx in (-step_p, 0, step_p):
                        for dy in (-step_p, 0, step_p):
                            cand = (best[0] + ds, best[1] + dx, best[2] + dy)
                            if cand == best: continue
                            v = iou(cand)
                            if v > best_v + 1e-5: best, best_v, improved = cand, v, True
        CAM_ADJUST[view] = best
        if verbose: print('camera %s: scale x%.3f dx %.0f dy %.0f  silhouette IoU %.3f' % ((view,) + best + (best_v,)))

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

def bake_part(f, part_name, views, T=2048, allowed=(3,), min_facing=0.1, tolerance=TOLERANCE, erosion=3):
    parts = [p for p in f.parts if p.name != 'low-poly']
    part = next(p for p in parts if p.name == part_name)
    tri_map, bary = lib.uv_raster(part.mesh.texcoords.astype(np.float64), part.triangles, T)
    ys, xs = np.nonzero(tri_map >= 0); tri = tri_map[ys, xs]; bc = bary[ys, xs]; tt = part.triangles[tri]
    Pw = (part.rest_positions[tt] * bc[:, :, None]).sum(1)
    e1 = part.rest_positions[part.triangles[:, 1]] - part.rest_positions[part.triangles[:, 0]]
    e2 = part.rest_positions[part.triangles[:, 2]] - part.rest_positions[part.triangles[:, 0]]
    nrm = np.cross(e1, e2); nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    acc = np.zeros((T, T, 3), np.float32); wsum = np.zeros((T, T), np.float32)
    vacc = np.zeros((len(part.rest_positions), 3)); vw = np.zeros(len(part.rest_positions))
    for view in views.values():
        Z = zbuffer(parts, view.project, view.depth)
        pos = view.project(Pw); px = np.clip(np.round(pos[:, 0]).astype(int), 0, W - 1); py = np.clip(np.round(pos[:, 1]).astype(int), 0, H - 1)
        seen = view.depth(Pw) >= Z[py, px] - tolerance
        facing = np.abs(nrm[tri] @ view.dvec)
        side = view.name in ('left', 'right')
        view_min = char.get('side_min_facing') if side else min_facing
        ok_label = np.zeros(len(tri), bool)
        for c in allowed: ok_label |= ndi.binary_erosion(view.lab == c, iterations=erosion)[py, px]
        ok = seen & ok_label & (facing > view_min)
        col = lib_bilinear(view.photo, pos[ok]); w = (facing[ok] ** 2).astype(np.float32) * (char.get('side_weight') if side else 1.0)
        np.add.at(acc, (ys[ok], xs[ok]), col * w[:, None]); np.add.at(wsum, (ys[ok], xs[ok]), w)
        for k in range(3):
            np.add.at(vacc, tt[ok][:, k], col * (w * bc[ok][:, k])[:, None]); np.add.at(vw, tt[ok][:, k], w * bc[ok][:, k])
        print(view.name, 'texels accepted: %.0f%%' % (100 * ok.mean()), flush=True)
    return acc, wsum, tri_map, (vacc, vw, part)

def lib_bilinear(img, xy):
    x = np.clip(xy[:, 0] - 0.5, 0, img.shape[1] - 1.001); y = np.clip(xy[:, 1] - 0.5, 0, img.shape[0] - 1.001)
    return np.stack([ndi.map_coordinates(img[:, :, k], [y, x], order=1) for k in range(3)], 1)

FILL_SIGMA = 14.0

def diffuse_vertex_colours(part, vacc, vw, iterations=400):
    """Colour per vertex: the photo's where seen, elsewhere diffused over the mesh (vertices at one position are one node)."""
    import scipy.sparse as sp
    P = part.rest_positions.astype(float); T = part.triangles
    key = np.round(P / 1e-4).astype(np.int64); _, node = np.unique(key, axis=0, return_inverse=True); node = node.ravel(); n = node.max() + 1
    colour = np.zeros((n, 3)); weight = np.zeros(n)
    np.add.at(colour, node, vacc); np.add.at(weight, node, vw)
    known = weight > 1e-6; colour[known] /= weight[known][:, None]
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); a, b = node[e[:, 0]], node[e[:, 1]]
    A = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)); A = (A + A.T).tocsr(); A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    c = colour.copy(); c[~known] = colour[known].mean(0)
    for _ in range(iterations):
        c = (A @ c) / np.maximum(deg, 1)[:, None]; c[known] = colour[known]
    print('vertex nodes %d, seen %.0f%%' % (n, 100 * known.mean()))
    return c[node]

def compose(acc, wsum, tri_map, base, vcol, part, saturate=0.35, detail=0.2):
    """The photo where views saw the texel; elsewhere the surface-diffused colour with the scan texture's fine detail on top."""
    T = acc.shape[0]
    seen = wsum > 0
    photo = np.where(seen[:, :, None], acc / np.maximum(wsum, 1e-9)[:, :, None], 0)
    ys, xs = np.nonzero(tri_map >= 0); tri = tri_map[ys, xs]
    # bary of every texel is needed again: recompute from the raster
    _, bary = lib.uv_raster(part.mesh.texcoords.astype(np.float64), part.triangles, T)
    bc = bary[ys, xs]; corners = part.triangles[tri]
    interp = np.zeros((T, T, 3), np.float32); interp[ys, xs] = (vcol[corners] * bc[:, :, None]).sum(1)
    covered = tri_map >= 0
    _, (iy, ix) = ndi.distance_transform_edt(~covered, return_indices=True); interp = interp[iy, ix]          # the gutter
    b = np.asarray(base.resize((T, T), Image.LANCZOS).convert('RGB'), np.float32)
    fine = b - np.stack([ndi.gaussian_filter(b[:, :, k], 5.0) for k in range(3)], 2)
    w = ndi.gaussian_filter(np.clip(wsum / saturate, 0, 1), 1.0) * seen
    out = w[:, :, None] * photo + (1 - w[:, :, None]) * (interp + detail * fine)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), 'RGB'), w

def normal_map(tex, weight, strength=0.02, fine=1.0, coarse=7.0):
    """A tangent-space normal picture from the band-passed luminance of ``tex``, where ``weight`` says the photo was seen."""
    a = np.asarray(tex.convert('RGB'), np.float32); lum = a @ np.array([0.3, 0.59, 0.11], np.float32)
    h = (ndi.gaussian_filter(lum, fine) - ndi.gaussian_filter(lum, coarse)) * np.clip(weight, 0, 1)
    gy, gx = np.gradient(h)
    n = np.stack([-strength * gx * 8, strength * gy * 8, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return Image.fromarray(((n * 0.5 + 0.5) * 255).astype(np.uint8), 'RGB')

def fur_weight(part, tex, collar=0.12):
    """A tex-sized picture in 0..1 that is 1 over the garment's fur: triangles in the top ``collar`` of its height where the texels are grey-brown and busy.

    The picture is a colour pattern everywhere else, which a normal map from its luminance would raise into relief; fur is the one surface whose
    luminance is height."""
    a = np.asarray(tex.convert('RGB'), np.float32); T = a.shape[0]
    lum = a @ np.array([0.3, 0.59, 0.11], np.float32); r, b = a[..., 0], a[..., 2]; sat = (a.max(2) - a.min(2)) / np.maximum(a.max(2), 1)
    mean = ndi.gaussian_filter(lum, 3.0); busy = np.sqrt(np.maximum(ndi.gaussian_filter(lum * lum, 3.0) - mean ** 2, 0)) > 9
    furry = ((r > b + 8) & (r - b < 46) & (lum > 38) & (lum < 170) & (sat > 0.12) & (sat < 0.34) & busy).astype(np.float32)
    tri_map, _ = lib.uv_raster(part.mesh.texcoords.astype(np.float64), part.triangles, T)
    ys, xs = np.nonzero(tri_map >= 0); tri = tri_map[ys, xs]
    share = np.bincount(tri, weights=furry[ys, xs], minlength=len(part.triangles)) / np.maximum(np.bincount(tri, minlength=len(part.triangles)), 1)
    height = part.rest_positions[part.triangles][:, :, 1].mean(1); top, low = height.max(), height.min()
    chosen = (share > 0.25) & (height > top - collar * (top - low))
    return ndi.gaussian_filter((chosen[np.maximum(tri_map, 0)] & (tri_map >= 0)).astype(np.float32), 1.5)

def bake_texture(f, name, views):
    """Photo-baked texture, its weight map and per-vertex colours for the part called ``name``."""
    part = next(p for p in f.parts if p.name == name)
    acc, wsum, tri_map, (vacc, vw, bpart) = bake_part(f, name, views)
    vcol = diffuse_vertex_colours(bpart, vacc, vw)
    base = part.garment.texture if part.garment.texture is not None else Image.new('RGB', (64, 64), (30, 30, 30))
    tex, w = compose(acc, wsum, tri_map, base, vcol, bpart, detail=0.2 if part.garment.texture is not None else 0.0)
    return tex, w, vcol, part

if __name__ == '__main__':
    from build import build as build_figure
    from PIL import Image as _I
    from dataclasses import replace
    from openglcontext_people.export import export_glb
    pass
    import json
    if char.get('sculpt'): lib.load_face_sculpt()
    face_extra = json.load(open('face_sliders.json')) if os.environ.get('FACE', '1') == '1' else None
    f, Cn, (macros, details) = build_figure(sys.argv[1], extra=face_extra, rear=(_I.open(char.get('rear')).convert('RGB') if char.get('braid') else None), decimate=float(os.environ['DECIMATE']) if os.environ.get('DECIMATE') else None, retopo=int(os.environ['RETOPO']) if os.environ.get('RETOPO') else None, level=os.environ.get('LEVEL') or None, braid_step=int(os.environ.get('BRAID_STEP', 8)), braid_sides=int(os.environ.get('BRAID_SIDES', 8)))
    import views as _views
    views = _views.setup_views(f, names=os.environ.get('VIEWS', 'front,back,left,right').split(','), refine=os.environ.get('REFINE', '1') == '1')
    import build as _bb; _bb.VIEWS = views
    baked = {}
    for name in ('scanned', 'madmanny_tight_leather_boots'):
        if not any(p.name == name for p in f.parts): continue
        if name == 'scanned' and os.environ.get('KEEP_GARMENT_TEXTURE') == '1':      # the garment's own picture was baked from the clothes-only sheet; the figure's photos see the coat smaller and under other light
            part = next(p for p in f.parts if p.name == name); tex = part.garment.texture
            u, v = part.mesh.texcoords[:, 0], part.mesh.texcoords[:, 1]; px = np.asarray(tex.convert('RGB'), np.float32)
            vcol = px[np.clip(((1 - v) * tex.height).astype(int), 0, tex.height - 1), np.clip((u * tex.width).astype(int), 0, tex.width - 1)]
            part.garment = replace(part.garment, normal=normal_map(tex, fur_weight(part, tex)) if NORMALS else None)
            baked[name] = (tex, vcol); print(name, 'texture kept, relief on the fur only'); continue
        t0 = time.time(); tex, w, vcol, part = bake_texture(f, name, views); print(name, 'baked in %.0fs' % (time.time() - t0))
        nmap = normal_map(tex, w); part.garment = replace(part.garment, texture=tex, normal=nmap if NORMALS else None, **({'fabric': char.get('fabric')} if (char.get('fabric') and name == 'scanned') else {}))
        baked[name] = (tex, vcol)
    for p in f.parts:                                           # the braid's weave: relief from its own picture
        if p.name == 'braid':
            p.garment = replace(p.garment, normal=normal_map(p.garment.texture, np.ones((p.garment.texture.height, p.garment.texture.width)), strength=0.05, fine=0.8, coarse=4.0) if NORMALS else None)
    tex, vcol = baked['scanned']; tex.save(sys.argv[2] + '_cloth.png')
    import build as _b
    import face_pipeline
    PORT = char.get('portrait')
    if char.get('recolour_iris'):
        _lm = face_pipeline.landmarks(PORT)[PORT]; _iris = _b.iris_colour(Image.open(PORT).convert('RGB'), _lm); print('iris colour', _iris.round(0)); _b.recolour_eyes(f, _iris)
    skin = _b.skin_of(f, macros, face_pipeline.portrait_colour(PORT))
    skin = _b.cover(f, skin, Cn, tex, vcol)
    skin = _b.match_hand_tone(f, skin)
    # the body under the clothes takes the photo's cloth, so that a gap in the scan shows leather and not a flat colour
    acc_c, w_c, _, _ = bake_part(f, 'body', views, T=skin.width, allowed=(3,), erosion=3, min_facing=0.1, tolerance=0.03)
    under = _b.covered_weight(f, skin.width); w_c = w_c * under
    seen_c = w_c > 0; photo_c = np.where(seen_c[:, :, None], acc_c / np.maximum(w_c, 1e-9)[:, :, None], 0)
    wc = ndi.gaussian_filter(np.clip(w_c / 0.35, 0, 1), 1.0) * seen_c
    arr = np.asarray(skin.convert('RGB'), np.float32); arr = arr * (1 - wc[:, :, None]) + photo_c * wc[:, :, None]
    skin = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), 'RGB')
    body_normal = normal_map(skin, wc, strength=0.02, fine=1.0, coarse=7.0)
    acc_s, w_s, _, (_, _, body_part) = bake_part(f, 'body', views, T=skin.width, allowed=(1,), erosion=1, min_facing=0.2)
    skin = lib.skin_from_views(skin, body_part, w_s, acc_s)                    # hands, neck and chest from the photos
    skin_pre = skin
    skin, (portrait, lm_p, lm_m, info) = face_pipeline.apply_face(f, skin, PORT)
    if char.get('face_relief'):                                  # relief from the portrait's shading where the face was painted
        d = np.abs(np.asarray(skin, np.float32) - np.asarray(skin_pre, np.float32)).sum(2)
        face_w = ndi.gaussian_filter((d > 10).astype(np.float32), 3.0)
        face_n = normal_map(skin, face_w, strength=char.get('face_relief'), fine=2.0, coarse=14.0)
        a = np.asarray(body_normal, np.float32); b = np.asarray(face_n, np.float32); w = face_w[:, :, None]
        body_normal = Image.fromarray(np.clip(a * (1 - w) + b * w, 0, 255).astype(np.uint8), 'RGB')
    import hair_pipeline
    if char.get('paint_hair'): skin = hair_pipeline.paint_head_hair(f, skin, _I.open(char.get('rear')).convert('RGB'), portrait, lm_p, lm_m, info)
    print('triangles by part:', {p.name: len(p.triangles) for p in f.parts}, 'total', sum(len(p.triangles) for p in f.parts))
    if NORMALS:
        bp = next(p for p in f.parts if p.name == 'body'); bp.garment = replace(bp.garment, normal=body_normal)
    open(sys.argv[2] + '.glb', 'wb').write(export_glb(f, skin, clips=['Idle_Loop', 'Walk_Loop'])); print('wrote', sys.argv[2])
