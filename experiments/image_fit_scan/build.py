"""Builds the figure: body shaped by the fitted sliders, scanned clothes carried onto it and bound by segment."""
import sys, os, numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from place import *            # ScanFit, unpose, C, T, UV, IMG, ...
from openglcontext_people.skins import skin_for
from openglcontext_people.wardrobe import tint
import lib
import char

EYES = char.get('eyes')
SLEEVE_CLEAN = None       # sleeves.remove_leftovers(...): drops what the rebuilt tubes did not replace of the old sleeves
SLEEVE_SIZE = 0           # the atlas side the tubes' strip was laid out for: the tubes' vertices are those in the strip
SLEEVE_PLACER = None      # sleeves.placer(...): puts a garment's rebuilt sleeve tubes along the figure's arms, after the garment is carried over

def shape_of(x, extra=None):
    macros = Macros(gender=char.get('gender'), african=0.0, asian=0.0, caucasian=1.0, age=char.get('age'), weight=float(x[NV]), muscle=char.get('muscle'), height=float(x[-1]), proportions=0.5)
    details = {k: float(v) for k, v in zip(DETAILS, x[NV + 1:-1])}
    details.update(extra or {})
    return macros, details

def smooth_normals(f):
    """The scan's normals welded across its UV seams, as the scan's vertices are laid out."""
    part = next(p for p in f.parts if p.name == 'scanned')
    part.rest_normals = lib.welded_normals(part.rest_positions.astype(float), part.triangles)

def inside_fraction(P, bp, bn, T):
    out = []
    for Q in (P, P[T].mean(1)):
        dist, idx = cKDTree(bp).query(Q); out.append((((Q - bp[idx]) * bn[idx]).sum(1) < 0.004).mean())
    return out

def build(xpath, extra=None, hair=None, clearance=float(os.environ.get('CLEARANCE', 0.010)), texture=None, verbose=True, rear=None, boots=char.get('boots'), decimate=None, retopo=None, level=None, braid_step=8, braid_sides=8, fill_holes=float(os.environ.get('FILL', 0.7)), clean_edges=True):
    hair = hair or char.get('hair')
    x = np.load(xpath); macros, details = shape_of(x)
    m = ScanFit(); m.shape(x)
    Cn = unpose(m, x)                                           # the scan, in the frame of the body ScanFit fitted
    T_, UV_ = T, UV
    if not boots:                                               # the scan's own feet: stretch it below the knee to stand where the body does
        _fp = make(dict(SPEC, hair='none', eyes=EYES)); _fp.reshape(*shape_of(x, extra)); _body = next(p for p in _fp.parts if p.name == 'body')
        _n = list(_fp.rig.names); knee = 0.5 * (_fp.heads[_n.index('leftLowerLeg')][1] + _fp.heads[_n.index('rightLowerLeg')][1])
        floor_b = float(_body.rest_positions[:, 1].min()); low = float(Cn[:, 1].min())
        if low - floor_b > 0.01:
            k = (knee - floor_b) / (knee - low); below = Cn[:, 1] < knee
            Cn = Cn.copy(); Cn[below, 1] = knee + (Cn[below, 1] - knee) * k
            if verbose: print('scan stretched below the knee x%.2f to reach the floor (%.3f m gap)' % (k, low - floor_b))
    if boots:                                                   # the scan's boots give way to the kit's: its legs are cut off at the boot top
        keep = Cn[:, 1] > boots - 0.01
        T_ = T[keep[T].all(1)]; used = np.unique(T_); remap = -np.ones(len(Cn), np.int64); remap[used] = np.arange(len(used))
        T_ = remap[T_]; Cn = Cn[used]; UV_ = UV[used]
        if verbose: print('scan cut at %.2f m: %d vertices, %d triangles kept' % (boots, len(used), len(T_)))
    macros, details = shape_of(x, extra)
    if level == 'hero': lib.register_level('hero', 14000)
    f0 = make(dict(SPEC, hair='none', eyes=EYES)); f0.reshape(macros, details)      # the body the figure will have
    names = list(f0.rig.names)
    body0 = next(p for p in f0.parts if p.name == 'body')
    bp, bn = body0.rest_positions.astype(float), body0.rest_normals.astype(float)
    if retopo:                                                  # outer shell only, decimated on its geometry, unwrapped afresh
        import xatlas
        from opengl_decimate import simplify, SimplifyOptions
        body_ = next(p for p in f0.parts if p.name == 'body'); bpos, bnrm = body_.rest_positions.astype(float), body_.rest_normals.astype(float)
        fn = np.cross(Cn[T_[:, 1]] - Cn[T_[:, 0]], Cn[T_[:, 2]] - Cn[T_[:, 0]]); cen = Cn[T_].mean(1)
        away = cen - bpos[cKDTree(bpos).query(cen)[1]]
        outer = (fn * away).sum(1) > 0
        if verbose: print('scan outer shell: %d of %d triangles face away from the body' % (outer.sum(), len(outer)))
        To = T_[outer]; used = np.unique(To); rm = -np.ones(len(Cn), np.int64); rm[used] = np.arange(len(used)); To = rm[To]; Po = Cn[used]
        Po, To, _ = lib.weld(Po, To)
        if fill_holes:
            Po, To, filled = lib.fill_small_holes(Po, To, fill_holes)
            if verbose: print('scan holes closed: %d loops under %.2f m' % (filled, fill_holes))
        if clean_edges:
            Po, To, cnt = lib.clean_boundary(Po, To, min_angle=float(os.environ.get('ANGLE', 24)), rounds=int(os.environ.get('ROUNDS', 5)), smooth=int(os.environ.get('SMOOTH', 8)))
            if verbose: print('scan boundary cleaned: %(fragments)d fragment triangles, %(slivers)d sliver triangles dropped' % cnt)
        r = simplify({'POSITION': Po.astype(np.float32)}, To.astype(np.uint32).ravel(), SimplifyOptions(target_count=int(retopo), weld_tolerance=1e-5))
        Pd = r.attributes['POSITION'].astype(np.float64); Td = r.indices.reshape(-1, 3).astype(np.uint32)
        vmap, Ti, uvs = xatlas.parametrize(Pd.astype(np.float32), Td)
        Cn = Pd[vmap]; T_ = Ti.astype(np.int64); UV_ = np.column_stack([uvs[:, 0], 1.0 - uvs[:, 1]]).astype(np.float32)
        if verbose: print('scan retopologised: %d triangles, %d vertices (deviation %.4f m), %d atlas vertices' % (len(T_), len(Pd), r.error, len(Cn)))
    elif decimate:                                              # fewer triangles, the UV charts kept
        from opengl_decimate import simplify, SimplifyOptions
        r = simplify({'POSITION': Cn.astype(np.float32), 'TEXCOORD_0': UV_.astype(np.float32)}, T_.astype(np.uint32).ravel(), SimplifyOptions(target_ratio=decimate))
        Cn = r.attributes['POSITION'].astype(float); UV_ = r.attributes['TEXCOORD_0'].astype(np.float32); T_ = r.indices.reshape(-1, 3).astype(np.int64)
        if verbose: print('scan decimated: %d triangles, %d vertices, deviation %.4f m' % (len(T_), len(Cn), r.error))
    if SLEEVE_PLACER: arm_shares = None             # rebuilt tubes carry the sleeves, and a garment with none has nothing in the arm's region to move
    else: Cn, arm_shares = lib.snap_sleeves(names, f0.heads, Cn, shoulder=float(os.environ.get('SLEEVE_RAMP', 0.10)), T=T_ if os.environ.get('SLEEVE_BY_TOPOLOGY', '1') == '1' else None)
    if SLEEVE_PLACER:
        arms = {}
        for side in ('left', 'right'):
            bones = [i for i, n in enumerate(names) if n.startswith(side) and any(k in n for k in ('UpperArm', 'LowerArm', 'Hand'))]; share = np.zeros(len(bp))
            for k in range(body0.bones.shape[1]): share += body0.weights[:, k] * np.isin(body0.bones[:, k], bones)
            arms[side] = bp[share > 0.5]
        Cn = SLEEVE_PLACER(Cn, UV_, names, f0.heads, arms, x[0])
        if SLEEVE_CLEAN: T_ = SLEEVE_CLEAN(Cn, T_, UV_, bp); print('sleeve leftovers dropped; %d triangles remain' % len(T_))
    for k in range(4): Cn, need = lib.push_out(Cn, T_, bp, bn, clearance=clearance, reach=0.10)
    try: import collide                                         # clothes_reduce's: cloth stood clear of body vertices that lie between its vertices
    except ImportError: collide = None
    if collide and os.environ.get('CLEAR_BODY', '1') == '1':
        Cn = collide.clear_body(Cn, T_, bp, bn, collide.segment_groups(names, body0.bones, body0.weights), clearance=clearance)
    if verbose: print('inside after push-out: vertices %.3f triangles %.3f' % tuple(inside_fraction(Cn, bp, bn, T_)))
    T_, turned = lib.orient_triangles(Cn, T_, bp)
    if verbose: print('triangles wound outward: %d of %d turned' % (turned, len(T_)))
    holds = lib.scan_holds(names, f0.heads, Cn, arm_shares)
    uv = np.column_stack([UV_[:, 0], 1.0 - UV_[:, 1]]).astype(np.float32)
    wardrobe.RECIPES['xplaced'] = lib.PlacedByPart(positions=Cn, triangles=T_, texcoords=uv, image=(None if retopo else (texture or IMG)), holds=holds, shape=f0.positions.copy())
    nrm = lib.oriented_vertex_normals(Cn, T_, bp)
    if rear is not None:
        import hair_pipeline
        V, tris, uv_b, tex_b = hair_pipeline.braid_mesh(f0, Cn, T_, rear, sides=braid_sides, ring_step=braid_step)
        wardrobe.RECIPES['xbraid'] = lib.PlacedByPart(positions=V, triangles=tris, texcoords=uv_b, image=tex_b, holds=None, shape=f0.positions.copy(), slot='hair', name='braid')
        hair = 'xbraid'
    wardrobe.RECIPES['xhair'] = lib.HairOverCloth(shell=Cn, shell_normals=nrm, shape=f0.positions.copy())
    if boots: wardrobe.RECIPES['xboots'] = lib.TallBoots(top=boots, shape=f0.positions.copy())
    f = make(dict(SPEC, over='xplaced', hair='xhair' if hair == 'plait_red' else hair, eyes=EYES, level=level, **({'shoes': 'xboots'} if boots else {}))); f.reshape(macros, details)
    smooth_normals(f)
    return f, Cn, (macros, details)

def skin_of(f, macros, colour=None):
    photo = np.array(Image.open(char.get('front_half')).convert('RGB')); seg = np.array(Image.open(char.get('seg_front')).convert('RGB'))
    cy = (seg[:, :, 0] < 90) & (seg[:, :, 1] > 200) & (seg[:, :, 2] > 200)
    colour = tuple(colour) if colour is not None else tuple(np.median(photo[cy], axis=0) / 255.0)
    return tint(skin_for(f, {'age': macros.age, 'weight': macros.weight, 'muscle': macros.muscle, 'height': macros.height, 'proportions': macros.proportions, 'gender': char.get('gender'), 'african': 0.0, 'asian': 0.0, 'caucasian': 1.0}), colour)

def hair_colour():
    """The median colour of the photo's hair pixels (back view, where most of the hair shows)."""
    photo = np.array(Image.open(char.get('back_half')).convert('RGB')); seg = np.array(Image.open(char.get('seg_back')).convert('RGB')).astype(float)
    m = np.linalg.norm(seg - np.array([110, 75, 20]), axis=2) < 50
    px = photo[m]; px = px[px.max(1) > 60]
    return np.median(px, axis=0)

def scalp(f, skin, colour, below=0.05, back=0.075, feather=0.012):
    """``skin`` with the scalp painted the hair's colour: the top of the head above the brow line and the back of it."""
    body = next(p for p in f.parts if p.name == 'body')
    names = list(f.rig.names); head_bones = [i for i, n in enumerate(names) if n.lower() in ('head', 'neck', 'jaw') or 'head' in n.lower()]
    hw = np.zeros(len(body.rest_positions))
    for k in range(body.bones.shape[1]): hw += body.weights[:, k] * np.isin(body.bones[:, k], head_bones)
    eyes = [p for p in f.parts if p.name == 'low-poly' or p.garment.slot == 'eyes']
    E = np.concatenate([p.rest_positions for p in eyes]).mean(0) if eyes else None
    P = body.rest_positions.astype(float)
    s = lambda v, w: np.clip(v / w + 0.5, 0, 1)
    top = s(P[:, 1] - (E[1] + below), feather)                                  # above the brow line
    rear = s((E[2] - back) - P[:, 2], feather) * s(P[:, 1] - (E[1] - 0.10), feather)         # behind the ears
    w = np.clip(np.maximum(top, rear), 0, 1) * np.clip(hw * 2 - 0.5, 0, 1)
    return lib.cover_skin(skin, body, w, np.tile(colour, (len(P), 1)))

VIEWS = None

def visible_skin(f, T):
    """Per body texel (T x T): 1 where a photo view sees the body's surface and the photo labels that pixel skin."""
    import bake_photo as B
    body = next(p for p in f.parts if p.name == 'body'); parts = [p for p in f.parts if p.name != 'low-poly']
    tri_map, bary = lib.uv_raster(body.mesh.texcoords.astype(np.float64), body.triangles, T)
    ys, xs = np.nonzero(tri_map >= 0); tri = tri_map[ys, xs]; tt = body.triangles[tri]; bc = bary[ys, xs]
    P = (body.rest_positions.astype(float)[tt] * bc[:, :, None]).sum(1)
    N = (body.rest_normals.astype(float)[tt] * bc[:, :, None]).sum(1)
    out = np.zeros((T, T), np.float32)
    for view in VIEWS.values():
        Z = B.zbuffer(parts, view.project, view.depth)
        q = view.project(P); px = np.clip(np.round(q[:, 0]).astype(int), 0, B.W - 1); py = np.clip(np.round(q[:, 1]).astype(int), 0, B.H - 1)
        vis = view.depth(P) >= Z[py, px] - 0.006
        skin_px = ndi.binary_erosion(view.lab == 1, iterations=1)[py, px] | ndi.binary_erosion(view.lab == 2, iterations=1)[py, px]
        ok = vis & skin_px & ((N @ view.dvec) > 0.05)
        out[ys[ok], xs[ok]] = 1.0
    return out

def match_hand_tone(f, skin):
    """The skin below the head with a per-channel gain so the hands' texels have the median colour of the photo's hands."""
    body = next(p for p in f.parts if p.name == 'body'); names = list(f.rig.names)
    def weight_of(keys):
        bones = [i for i, n in enumerate(names) if any(k in n for k in keys)]; w = np.zeros(len(body.rest_positions))
        for k in range(body.bones.shape[1]): w += body.weights[:, k] * np.isin(body.bones[:, k], bones)
        return w
    hand_w = weight_of(('Hand', 'Thumb', 'Index', 'Middle', 'Ring', 'Little')); head_w = weight_of(('head', 'Head', 'neck', 'Neck', 'jaw', 'Jaw'))
    T = skin.width; tri_map, bary = lib.uv_raster(body.mesh.texcoords.astype(np.float64), body.triangles, T)
    ys, xs = np.nonzero(tri_map >= 0); tt = body.triangles[tri_map[ys, xs]]
    hand = hand_w[tt].min(1) > 0.8; below = head_w[tt].max(1) < 0.3
    view = VIEWS['front']; rows = np.arange(view.photo.shape[0])[:, None] * np.ones((1, view.photo.shape[1]))
    split = char.get('halves_split'); sel = (view.lab == 1) & (rows > char.get('hand_rows_min'))
    sel[:, split:] = False
    target = np.median(view.photo[sel], axis=0)
    img = np.asarray(skin.convert('RGB'), np.float32).copy()
    base = img[ys[hand], xs[hand]].mean(0); gain = np.clip(target / base, 0.45, 1.2)
    print('hand tone: base %s photo %s gain %s' % (base.round(0), target.round(0), gain.round(2)))
    img[ys[below], xs[below]] *= gain
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), 'RGB')

def texel_scalar(part, scalar, T):
    """A per-vertex scalar interpolated into a T x T picture over the part's UV layout."""
    tri_map, bary = lib.uv_raster(part.mesh.texcoords.astype(np.float64), part.triangles, T)
    ys, xs = np.nonzero(tri_map >= 0); tt = part.triangles[tri_map[ys, xs]]
    out = np.zeros((T, T), np.float32); out[ys, xs] = (scalar[tt] * bary[ys, xs]).sum(1); return out

def covered_weight(f, T):
    """Per body texel: 1 where the body is under the clothes (not head, neck or hands), as a T x T picture."""
    body = next(p for p in f.parts if p.name == 'body'); names = list(f.rig.names)
    bones = [i for i, n in enumerate(names) if any(k in n.lower() for k in ('head', 'neck', 'hand', 'thumb', 'index', 'middle', 'ring', 'little', 'jaw'))]
    w = np.zeros(len(body.rest_positions))
    for k in range(body.bones.shape[1]): w += body.weights[:, k] * np.isin(body.bones[:, k], bones)
    return 1.0 - np.clip(texel_scalar(body, w, T) * 2.0, 0, 1)

def cover(f, skin, Cn, texture=None, vcol=None):
    """The body's texture under the clothes takes the clothes' colour; only the head, neck, hands and the chest near the
    neckline stay skin."""
    texture = texture or IMG
    body = next(p for p in f.parts if p.name == 'body')
    names = list(f.rig.names)
    exposed = [i for i, n in enumerate(names) if any(k in n.lower() for k in ('head', 'neck', 'hand', 'thumb', 'index', 'middle', 'ring', 'little', 'eye', 'jaw'))]
    skin_w = np.zeros(len(body.rest_positions))
    for k in range(body.bones.shape[1]): skin_w += body.weights[:, k] * np.isin(body.bones[:, k], exposed)
    dist, idx = cKDTree(Cn).query(body.rest_positions.astype(float))
    arr = np.asarray(texture.convert('RGB'), np.float32); blur = ndi.uniform_filter(arr, size=(9, 9, 1))
    px = np.clip((UV[:, 0] * texture.width).astype(int), 0, texture.width - 1); py = np.clip((UV[:, 1] * texture.height).astype(int), 0, texture.height - 1)
    reach = float(os.environ.get('COVER_REACH', 0.05)); near = np.clip((reach - dist) / (0.4 * reach), 0.0, 1.0)
    weight = np.clip(np.maximum(near, 1.0 - skin_w * 2.0) , 0.0, 1.0) * (1.0 - np.clip(skin_w * 2.0, 0, 1))
    colour = vcol[idx] if vcol is not None else blur[py, px][idx]
    covered = lib.cover_skin(skin, body, weight, colour)
    keep = ndi.gaussian_filter(visible_skin(f, skin.width), 2.0)[:, :, None]
    a = np.asarray(skin.convert('RGB'), np.float32); c = np.asarray(covered.convert('RGB'), np.float32)
    return Image.fromarray(np.clip(c * (1 - keep) + a * keep, 0, 255).astype(np.uint8), 'RGB')

if __name__ == '__main__':
    xpath, out = sys.argv[1], sys.argv[2]
    f, Cn, (macros, details) = build(xpath)
    skin = cover(f, skin_of(f, macros), Cn)
    open(out + '.glb', 'wb').write(export_glb(f, skin, clips=['Idle_Loop', 'Walk_Loop'])); print('wrote', out)
    if len(sys.argv) > 3:
        import overlay; overlay.overlay(f, np.asarray(Image.open(char.get('sheet')).convert('RGB')), sys.argv[3])

IRIS_CENTRES = ((300, 720), (722, 300))      # the two irises in the pack's eye picture
IRIS_RADIUS = 118

def iris_colour(portrait, lm):
    """Median colour of the portrait's irises (landmarks 468 and 473 are the centres, 469-472 and 474-477 the rims)."""
    a = np.asarray(portrait.convert('RGB'), np.float32); cols = []
    for c, rim in ((468, range(469, 473)), (473, range(474, 478))):
        centre = np.array(lm[c][:2]); r = np.mean([np.linalg.norm(np.array(lm[i][:2]) - centre) for i in rim])
        yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]; m = (xx - centre[0]) ** 2 + (yy - centre[1]) ** 2 < (0.75 * r) ** 2
        px = a[m]; lum = px @ np.array([0.3, 0.59, 0.11]); px = px[(lum > 45) & (lum < 215)]
        if len(px): cols.append(np.median(px, axis=0))
    return np.mean(cols, axis=0)

def recolour_eyes(f, target):
    """The eye picture with its irises in ``target`` (RGB 0-255), keeping the picture's own fibre detail."""
    eye = next(p for p in f.parts if p.name == 'low-poly'); g = eye.garment
    a = np.asarray(g.texture.convert('RGB'), np.float32).copy(); lum = a @ np.array([0.3, 0.59, 0.11], np.float32)
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    for cx, cy in IRIS_CENTRES:
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2); disc = (d < IRIS_RADIUS) & (lum > 55)
        mean = lum[disc].mean(); edge = np.clip((IRIS_RADIUS - d) / 6.0, 0, 1)
        tone = np.clip(lum / mean, 0.3, 1.8)[..., None] * np.asarray(target, np.float32)
        w = (disc * edge)[..., None]; a = a * (1 - w) + tone * w
    from dataclasses import replace as _r
    eye.garment = _r(g, texture=Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), 'RGB'))
