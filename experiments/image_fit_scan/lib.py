"""Experiment harness: a dressed openglcontext_people figure driven by a flat parameter vector, projected into the sheet's views."""
import numpy as np
from dataclasses import dataclass
from openglcontext_people.generate import build_figure
from openglcontext_people.bodyshape import Macros
from openglcontext_people.figure import Figure
from openglcontext_people.rigging import Pose, _rotation_matrices

class TwoOverFigure(Figure):
    """Wears a second 'over' garment (the apron) beside the vest: the engine's slot holds one."""
    extra: list = []
    def worn(self):
        return super().worn() + [p for name in self.extra for p in self.pieces('over', name)]

def make(values, extra=()):
    f = build_figure({**values, 'detail': 'full'})
    f.__class__ = TwoOverFigure
    f.extra = list(extra)
    f.outfit = {**f.outfit, '_'+'x': 'none'} if False else f.outfit
    f.parts = []              # force a redress with the extra garments
    f.level = 'x'
    f.dress({k: v for k, v in f.outfit.items() if k != 'eyes'} | {'eyes': values.get('eyes', 'brown')}, values.get('level'))
    return f

# pose parameters: name -> number of dof (axis-angle in the parent frame)
POSE = ['leftUpperArm', 'rightUpperArm', 'leftLowerArm', 'rightLowerArm', 'leftHand', 'rightHand',
        'leftUpperLeg', 'rightUpperLeg', 'leftLowerLeg', 'rightLowerLeg', 'spine', 'chest', 'head', 'leftFoot', 'rightFoot']

def rotvec_quat(v):
    a = np.linalg.norm(v)
    if a < 1e-9: return np.array([0, 0, 0, 1.0])
    ax = v / a
    return np.r_[ax * np.sin(a / 2), np.cos(a / 2)]

def posed_parts(f, pose):
    """pose: {bone: rotvec}. Returns [(part, positions)]"""
    rot = np.tile([0, 0, 0, 1.0], (len(f.rig.names), 1))
    for bone, v in pose.items():
        rot[f.rig.names.index(bone)] = rotvec_quat(np.asarray(v, float))
    p = Pose(f.rig, f.heads, rot, f.rest)
    return [(part, p.skin(part.rest_positions, part.bones, part.weights, part.rest_normals)[0]) for part in f.parts]

@dataclass
class Cam:
    s: float; tx: float; ty: float; back: bool = False
    def project(self, P):
        x = -P[:, 0] if self.back else P[:, 0]
        return np.stack([self.s * x + self.tx, self.ty - self.s * P[:, 1]], 1)

# -- experiment recipes: parametric garments built from the pack's meshes by tailoring --------------------
from dataclasses import dataclass, replace as _replace
from openglcontext_people import wardrobe
from openglcontext_people.clothing import Garment
from openglcontext_people.materials import cloth_texture
from openglcontext_people.tailoring import cut_at, cut_below

@dataclass(frozen=True)
class Shirt(wardrobe.Recipe):
    """A long-sleeved shirt: the tunic cut off at a share of the body's height."""
    base: str = 'elvs_male_shirt_untucked_bd1'
    fabric: str = 'linen'
    dye: str = 'bleached'
    hem: float = 0.54
    slot: str = 'top'
    def build(self, pack, neutral, level=None, body=None, under=()):
        g = Garment.load(pack, 'top', self.base)
        g = cut_below(g, neutral, self.hem * float(neutral[:, 1].max()))
        return [_replace(g, texture=cloth_texture(self.fabric, self.dye), colour=(1, 1, 1), transparent=False, fabric=self.fabric)]

@dataclass(frozen=True)
class Oxford(wardrobe.Recipe):
    """A low shoe: a pack shoe cut off above the ankle."""
    base: str = 'shoes02'
    top: float = 0.105
    fabric: str = 'leather'
    dye: str = 'walnut'
    slot: str = 'shoes'
    def build(self, pack, neutral, level=None, body=None, under=()):
        g = Garment.load(pack, 'shoes', self.base)
        g = cut_at(g, neutral, self.top)
        return [_replace(g, texture=cloth_texture(self.fabric, self.dye), colour=(1, 1, 1), transparent=False, fabric=self.fabric)]

wardrobe.RECIPES['xshirt'] = Shirt()
wardrobe.RECIPES['xoxford'] = Oxford()

from openglcontext_people.tailoring import keep_triangles, METRES_PER_UNIT

@dataclass(frozen=True)
class Waistcoat(wardrobe.Recipe):
    """A sleeveless vest with a V neck of chosen depth, cut from the plain shirt mesh."""
    base: str = 'elvs_crude_t-shirt_male'
    fabric: str = 'wool'
    dye: str = 'walnut'
    hem: float = 0.53
    v_tip: float = 0.74       # height share where the V closes
    v_half: float = 0.06     # half-width of the V at the neck, metres
    clearance: float = 0.022
    slot: str = 'over'
    def build(self, pack, neutral, level=None, body=None, under=()):
        g = Garment.load(pack, 'top', self.base)
        height = float(neutral[:, 1].max()); hem = self.hem * height; tip = self.v_tip * height
        fitted = g.fit(neutral); corners = fitted[g.mesh.base_triangles]; centres = corners.mean(axis=1)
        top = float(fitted[:, 1].max())
        opening = 0.010 + (self.v_half - 0.010) * np.clip((centres[:, 1] - tip) / max(top - 0.05 - tip, 1e-9), 0.0, 1.0)
        keep = ((np.abs(corners[:, :, 0]).max(axis=1) <= 0.105 * height) & (centres[:, 1] > hem - 0.03))
        g = keep_triangles(g, keep)
        # the V: vertices of the front inside the opening are moved out onto its edge, so the edge is a clean
        # line and the triangles left wholly inside it collapse and are dropped
        fitted = g.fit(neutral); n = len(fitted)
        opening = 0.010 + (self.v_half - 0.010) * np.clip((fitted[:, 1] - tip) / max(top - 0.05 - tip, 1e-9), 0.0, 1.0)
        inside = (np.abs(fitted[:, 0]) < opening) & (fitted[:, 2] > 0.0) & (fitted[:, 1] > tip)
        factor = g.scale_factors(neutral)
        offsets = g.offsets.copy()
        shift = np.sign(np.where(fitted[:, 0] == 0, 1.0, fitted[:, 0])) * opening - fitted[:, 0]
        offsets[inside, 0] += shift[inside] / (METRES_PER_UNIT * factor[0])
        g = _replace(g, offsets=offsets)
        gone = inside[g.mesh.source][g.mesh.triangles].all(axis=1)
        v = cut_below(keep_triangles(g, ~gone), neutral, hem)
        return [_replace(v, texture=cloth_texture(self.fabric, self.dye), colour=(1, 1, 1), transparent=False,
                         fabric=self.fabric, lift=self.clearance, ceiling=None, slot=self.slot)]
wardrobe.RECIPES['xvest'] = Waistcoat()

CLS = {'body': 1, 'elvs_ruffle_sleeve_peasant_blouse_1': 2, 'elvs_crude_t-shirt_male': 3, 'apron-waist': 4, 'apron-waist-straps': 4,
       'toigo_wool_pants': 5, 'shoes02': 6, 'shoes02-x': 6, 'shoes01': 6, 'shoes03': 6, 'shoes04': 6, 'shoes05': 6, 'shoes06': 6, 'rehmanpolanski_viking_tunic': 2, 'elvs_male_shirt_untucked_bd1': 2, 'apron-xwaist': 4, 'apron-xwaist-straps': 4, 'toigo_fisherman_sweater': 2, 'punkduck_lace_up_blouse': 2, 'mindfront_male_trousers_1': 5, 'elvs_male_trouser': 5, 'low-poly': 1}

# a waist apron whose top edge starts under the vest's hem
wardrobe.APRONS['xwaist'] = ([(0.56, 0.20), (0.50, 0.225), (0.32, 0.24)], (0.53, 0.47), 0.012, False, 0.545)
wardrobe.RECIPES['xapron'] = wardrobe.Apron('xwaist', 'canvas', 'walnut')

# -- clothes from an image-to-3D mesh, bound to the body -------------------------------------------------
import json as _json, struct as _struct, io as _io
from PIL import Image as _Image
from openglcontext_people.tailoring import attachment as _attachment
from openglcontext_people.clothing import GroupMesh as _GroupMesh

def load_glb_mesh(path):
    d = open(path, 'rb').read(); n = _struct.unpack('<I', d[12:16])[0]
    j = _json.loads(d[20:20 + n]); blob = d[20 + n + 8:]
    def acc(i):
        a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]
        dt = {5126: '<f4', 5125: '<u4', 5123: '<u2'}[a['componentType']]; w = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3}[a['type']]
        off = v.get('byteOffset', 0) + a.get('byteOffset', 0)
        return np.frombuffer(blob, dt, a['count'] * w, off).reshape(-1, w)
    p = j['meshes'][0]['primitives'][0]
    P = acc(p['attributes']['POSITION']).astype(np.float64); uv = acc(p['attributes']['TEXCOORD_0']).astype(np.float32)
    T = acc(p['indices']).reshape(-1, 3).astype(np.int64)
    iv = j['bufferViews'][j['images'][0]['bufferView']]
    img = _Image.open(_io.BytesIO(blob[iv.get('byteOffset', 0):iv.get('byteOffset', 0) + iv['byteLength']])).convert('RGB')
    return P, uv, T, img

@dataclass(frozen=True)
class Scanned(wardrobe.Recipe):
    """A garment set from a generated mesh: scaled and placed on the body, bound to its surface."""
    path: str = 'base.glb'
    scale: float = 1.5
    dy: float = 0.0
    dz: float = 0.0
    dx: float = 0.0
    slot: str = 'over'
    def build(self, pack, neutral, level=None, body=None, under=()):
        P, uv, T, img = load_glb_mesh(self.path)
        P = P * self.scale + np.array([self.dx, self.dy, self.dz])
        g = _attachment(body, neutral, 'scanned', P, T, slot=self.slot)
        mesh = _GroupMesh(g.mesh.name, g.mesh.source, np.column_stack([uv[:, 0], 1.0 - uv[:, 1]]).astype(np.float32), g.mesh.triangles, g.mesh.base_triangles)
        return [_replace(g, mesh=mesh, texture=img, colour=(1, 1, 1), double_sided=True)]
wardrobe.RECIPES['xscan'] = Scanned()

@dataclass(frozen=True)
class Placed(wardrobe.Recipe):
    """A scanned garment whose vertices are already in the neutral body's frame (metres)."""
    positions: object = None
    triangles: object = None
    texcoords: object = None
    image: object = None
    slot: str = 'over'
    def build(self, pack, neutral, level=None, body=None, under=()):
        g = _attachment(body, neutral, 'scanned', self.positions, self.triangles, slot=self.slot)
        mesh = _GroupMesh(g.mesh.name, g.mesh.source, self.texcoords, g.mesh.triangles, g.mesh.base_triangles)
        return [_replace(g, mesh=mesh, texture=self.image, colour=(1, 1, 1), double_sided=True)]

# -- binding a scanned garment by segment ----------------------------------------------------------------
def _smooth01(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0); return t * t * (3.0 - 2.0 * t)

def _polyline_nearest(P, line):
    """Closest point on a polyline, its distance, and the arc length of that point from the start."""
    best_d = np.full(len(P), np.inf); best_p = np.zeros_like(P); best_s = np.zeros(len(P)); run = 0.0
    for a, b in zip(line[:-1], line[1:]):
        e = b - a; L2 = float(e @ e); t = np.clip(((P - a) @ e) / L2, 0.0, 1.0)
        q = a + t[:, None] * e; d = np.linalg.norm(P - q, axis=1); better = d < best_d
        best_d[better] = d[better]; best_p[better] = q[better]; best_s[better] = run + t[better] * np.sqrt(L2)
        run += np.sqrt(L2)
    return best_p, best_d, best_s

def scan_holds(names, heads, P, arm_shares=None, arm_radius=(0.05, 0.10), leg_radius=(0.09, 0.12), ramp=0.15, blend=0.07):
    """Places and shares to bind ``P`` (neutral frame): each vertex follows its own nearest body surface, an arm,
    a leg it lies on, or (hanging cloth below the hips) both legs."""
    h = lambda n: heads[list(names).index(n)]
    lines = {}
    for side in ('left', 'right'):
        up, lo, hd = h(side + 'UpperArm'), h(side + 'LowerArm'), h(side + 'Hand')
        lines[side + 'arm'] = np.array([up, lo, hd, hd + 0.5 * (hd - lo)])
        lines[side + 'leg'] = np.array([h(side + 'UpperLeg'), h(side + 'LowerLeg'), h(side + 'Foot')])
    hips = float(0.5 * (h('leftUpperLeg')[1] + h('rightUpperLeg')[1]))
    N = len(P); x, y = P[:, 0], P[:, 1]
    shares, places = [], []
    # arms: close to an arm's axis and away from the shoulder joint
    arm = {}
    for side, sg in (('left', 1.0), ('right', -1.0)):
        q, d, s = _polyline_nearest(P, lines[side + 'arm'])
        a = (1.0 - _smooth01(d, *arm_radius)) * _smooth01(s, 0.0, 0.08) * (sg * x > 0.05) * (y > hips)
        if arm_shares is not None: a = arm_shares[side]
        arm[side] = (a, q)
    # legs: close to a leg's axis, below the crotch
    leg = {}
    for side, sg in (('left', 1.0), ('right', -1.0)):
        q, d, s = _polyline_nearest(P, lines[side + 'leg'])
        l = (1.0 - _smooth01(d, *leg_radius)) * (sg * x > -0.02) * (y < hips + 0.03)
        leg[side] = (l, q)
    lone = np.minimum(arm['left'][0] + arm['right'][0] + leg['left'][0] + leg['right'][0], 1.0)
    # hanging cloth: the share of what is not on a limb that moves with the legs, left against right across the middle
    lg = _smooth01(hips - y, 0.0, ramp) * (1.0 - lone)
    right = _smooth01(x + blend, 0.0, 2 * blend)                       # 1 on the left side (+x)
    left_leg_share = lg * right; right_leg_share = lg * (1.0 - right)
    own = np.clip(1.0 - lone - lg, 0.0, 1.0)
    held = P.copy(); held[:, 1] = np.maximum(held[:, 1], hips)
    def leg_place(side):
        line = lines[side + 'leg']; yy = np.clip(y, line[-1][1], line[0][1])
        k = np.interp(-yy, -line[:, 1], np.arange(len(line)))        # position along the leg at this height
        axis = np.stack([np.interp(-yy, -line[:, 1], line[:, c]) for c in range(3)], 1)
        return np.column_stack([axis[:, 0], y, P[:, 2]])
    items = [(own, held), (arm['left'][0], arm['left'][1]), (arm['right'][0], arm['right'][1]),
             (leg['left'][0], leg['left'][1]), (leg['right'][0], leg['right'][1]),
             (left_leg_share, leg_place('left')), (right_leg_share, leg_place('right'))]
    total = sum(s for s, _ in items)
    return [(s / np.maximum(total, 1e-9), p) for s, p in items]

@dataclass(frozen=True)
class PlacedByPart(wardrobe.Recipe):
    """A scanned garment in the neutral frame bound by segment: ``holds`` are (shares, places)."""
    positions: object = None
    triangles: object = None
    texcoords: object = None
    image: object = None
    holds: object = None
    shape: object = None        # the body's base-mesh positions in the frame ``positions`` is in
    slot: str = 'over'
    name: str = 'scanned'
    def build(self, pack, neutral, level=None, body=None, under=()):
        g = _attachment(body, self.shape if self.shape is not None else neutral, self.name, self.positions, self.triangles, slot=self.slot, holds=self.holds)
        mesh = _GroupMesh(g.mesh.name, g.mesh.source, self.texcoords, g.mesh.triangles, g.mesh.base_triangles)
        return [_replace(g, mesh=mesh, texture=self.image, colour=(1, 1, 1), double_sided=True)]

def _arc_rotation(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c = float(a @ b)
    if np.linalg.norm(v) < 1e-9: return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c)

def sleeve_component(P, T, sel, seeds):
    """The vertices of ``sel`` joined to ``seeds`` through triangles of ``T`` whose corners are all in ``sel``; texture seams join by position."""
    key = np.round(P / 1e-5).astype(np.int64); _, welded = np.unique(key, axis=0, return_inverse=True); welded = welded.ravel()
    inside = np.zeros(welded.max() + 1, bool); inside[welded[sel]] = True
    tri = welded[T][inside[welded[T]].all(1)]
    parent = np.arange(len(inside))
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b, c in tri: ra = find(a); parent[find(b)] = ra; parent[find(c)] = ra
    roots = {find(v) for v in welded[seeds]}
    return np.array([find(v) in roots and inside[v] for v in welded])

def snap_sleeves(names, heads, P, radius=(0.11, 0.16), shoulder=0.10, T=None):
    """Moves each sleeve of ``P`` (neutral frame) onto the body's arm: the sleeve's axis, fitted to its vertices, is
    carried onto the arm's line, blended off towards the shoulder. Returns the moved points and each side's share.

    With the triangles ``T`` the sleeve is the part of the garment joined to its cuff inside the sleeve's region and moves as one piece; without them
    the share falls off with the distance from the sleeve's axis between the two ``radius`` values, which leaves a baggy sleeve's widest vertices behind."""
    h = lambda n: heads[list(names).index(n)]
    out = P.copy(); shares = {}
    for side, sg in (('left', 1.0), ('right', -1.0)):
        S, E, W = h(side + 'UpperArm'), h(side + 'LowerArm'), h(side + 'Hand')
        bax = (W - S) / np.linalg.norm(W - S)
        sel = (sg * P[:, 0] > S[0] * sg + 0.03) & (P[:, 1] > W[1] - 0.14) & (P[:, 1] < S[1] + 0.005)
        if T is not None:
            along_sel = (P - S) @ bax; cuff = sel & (along_sel > np.percentile(along_sel[sel], 92))
            sel = sleeve_component(P, T, sel, np.nonzero(cuff)[0])
        pts = P[sel]
        for _ in range(3):                                           # axis of the sleeve, trimmed to its inliers
            c = pts.mean(0); ax = np.linalg.svd(pts - c, full_matrices=False)[2][0]; ax *= np.sign(ax[0]) * sg
            r = np.linalg.norm((pts - c) - ((pts - c) @ ax)[:, None] * ax, axis=1)
            pts = pts[r < max(np.percentile(r, 80), 0.05)]
        c = pts.mean(0); ax = np.linalg.svd(pts - c, full_matrices=False)[2][0]; ax *= np.sign(ax[0]) * sg
        Rm = _arc_rotation(ax, bax)
        c_new = S + ((c - S) @ bax) * bax                            # the centre, carried onto the arm's line
        moved = c_new + (P - c) @ Rm.T
        along = (P - c) @ ax; radial = np.linalg.norm((P - c) - along[:, None] * ax, axis=1)
        s_from_shoulder = (P - S) @ bax
        reach = sel.astype(float) if T is not None else (1.0 - _smooth01(radial, *radius))
        a = reach * _smooth01(s_from_shoulder, 0.0, shoulder) * (sg * P[:, 0] > 0.05) * (P[:, 1] > W[1] - 0.14)
        out = out + a[:, None] * (moved - P); shares[side] = a
        print(side, 'sleeve vertices', int(sel.sum()), 'inliers', len(pts), 'axis', ax.round(2), 'body', bax.round(2),
              'moved by %.3f m' % np.linalg.norm(c_new - c))
    return out, shares

import scipy.sparse as _sp
from scipy.spatial import cKDTree as _KD

def push_out(P, T, body_pos, body_nrm, clearance=0.008, reach=0.07, smooth=3):
    """Moves vertices of the shell ``P`` outward along the body's normals until they stand ``clearance`` above its
    surface, looking only at vertices from ``reach`` inside to the clearance outside; the displacement is smoothed
    over the mesh so the shell stays whole."""
    key = np.round(P / 1e-5).astype(np.int64); _, group = np.unique(key, axis=0, return_inverse=True); group = group.ravel()       # a texture seam splits one place into several vertices: they move as one
    Pg = np.zeros((group.max() + 1, 3)); Pg[group] = P; Tg = group[T]
    dist, idx = _KD(body_pos).query(Pg)
    signed = ((Pg - body_pos[idx]) * body_nrm[idx]).sum(1)
    need = np.where((signed > -reach) & (signed < clearance) & (dist < reach + clearance), clearance - signed, 0.0)
    d = need[:, None] * body_nrm[idx]
    n = len(Pg); rows = np.r_[Tg[:, 0], Tg[:, 1], Tg[:, 2], Tg[:, 1], Tg[:, 2], Tg[:, 0]]; cols = np.r_[Tg[:, 1], Tg[:, 2], Tg[:, 0], Tg[:, 0], Tg[:, 1], Tg[:, 2]]
    A = _sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr(); A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    for _ in range(smooth):                                          # spread the displacement to the neighbours, never reduce it
        spread = (A @ d) / np.maximum(deg, 1)[:, None]
        d = np.where((need > 0)[:, None], d, spread * 0.7 + d * 0.3)
    return P + d[group], need[group]

# -- covering the body under a shell with the shell's colour --------------------------------------------
from scipy import ndimage as ndi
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


def cover_skin(skin, part, weight, colour):
    """``skin`` (PIL) with the texels of ``part``'s UV layout blended towards a per-vertex ``colour`` by a per-vertex ``weight``."""
    T = skin.width
    tri_map, bary = uv_raster(part.mesh.texcoords.astype(np.float64), part.triangles, T)
    ys, xs = np.nonzero(tri_map >= 0); tri = tri_map[ys, xs]; bc = bary[ys, xs]; corners = part.triangles[tri]
    w = (weight[corners] * bc).sum(1); c = (colour[corners] * bc[:, :, None]).sum(1)
    img = np.asarray(skin.convert('RGB'), np.float32).copy()
    img[ys, xs] = img[ys, xs] * (1 - w[:, None]) + c * w[:, None]
    covered = np.zeros((T, T), bool); covered[ys, xs] = True            # the gutter around the islands takes the nearest texel
    _, (iy, ix) = ndi.distance_transform_edt(~covered, return_indices=True)
    img = img[iy, ix]
    return _Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), 'RGB')

# -- hair laid over the scanned clothes -----------------------------------------------------------------
from openglcontext_people.hair import build_style as _build_style
from openglcontext_people.tailoring import bind_points as _bind_points

def oriented_vertex_normals(P, T, body_pos):
    """Area-weighted vertex normals of the shell, each turned to face away from the body."""
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); N = np.zeros_like(P)
    for k in range(3): np.add.at(N, T[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    away = P - body_pos[_KD(body_pos).query(P)[1]]
    return np.where(((N * away).sum(1) < 0)[:, None], -N, N)

@dataclass(frozen=True)
class HairOverCloth(wardrobe.Recipe):
    """A hair style built for the head, fitted to the shaped body and then pushed outside a shell worn over it."""
    style: str = 'plait'
    colour: str = 'red'
    shell: object = None
    shell_normals: object = None
    shape: object = None
    clearance: float = 0.012
    reach: float = 0.15
    slot: str = 'hair'
    def build(self, pack, neutral, level=None, body=None, under=()):
        g = _build_style(self.style, self.colour, body, neutral)
        P = g.fit(self.shape).astype(float)
        tree = _KD(self.shell); dist, idx = tree.query(P)
        signed = ((P - self.shell[idx]) * self.shell_normals[idx]).sum(1)
        need = np.where((dist < self.reach) & (signed < self.clearance), self.clearance - signed, 0.0)
        P2 = P + need[:, None] * self.shell_normals[idx]
        a, w, o = _bind_points(body, self.shape, P2)
        print('hair vertices pushed outside the cloth: %d of %d, up to %.3f m' % ((need > 0).sum(), len(P), need.max()))
        return [_replace(g, anchors=a, weights=w, offsets=o)]

def welded_normals(P, T, tolerance=1e-4):
    """Vertex normals where vertices at one position (the copies along UV seams) share one normal."""
    key = np.round(np.asarray(P, float) / tolerance).astype(np.int64)
    _, node = np.unique(key, axis=0, return_inverse=True); node = node.ravel()
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])          # area weighted
    acc = np.zeros((node.max() + 1, 3))
    for k in range(3): np.add.at(acc, node[T[:, k]], fn)
    acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    return acc[node].astype(np.float32)

# -- boots taller than the kit's ------------------------------------------------------------------------
@dataclass(frozen=True)
class TallBoots(wardrobe.Recipe):
    """A pack boot whose shaft is stretched above the ankle to reach ``top`` metres on the shaped body ``shape``."""
    base: str = 'madmanny_tight_leather_boots'
    top: float = 0.44
    pivot: float = 0.09
    shape: object = None
    slot: str = 'shoes'
    def build(self, pack, neutral, level=None, body=None, under=()):
        g = Garment.load(pack, 'shoes', self.base)
        P = g.fit(self.shape).astype(float); own = P[:, 1].max()
        k = (self.top - self.pivot) / (own - self.pivot)
        P2 = P.copy(); up = P[:, 1] > self.pivot; P2[up, 1] = self.pivot + (P[up, 1] - self.pivot) * k
        a, w, o = _bind_points(body, self.shape, P2)
        print('boots stretched x%.2f above %.2f m: top %.3f -> %.3f m' % (k, self.pivot, own, P2[:, 1].max()))
        return [_replace(g, anchors=a, weights=w, offsets=o, texture=None, colour=(0.1, 0.1, 0.1), reducible=False)]

# -- closing the holes in a scanned shell ---------------------------------------------------------------
from collections import defaultdict as _dd

def weld(P, T, tolerance=1e-4):
    """The mesh with vertices at one position merged: positions (the mean of each group) and triangles."""
    key = np.round(np.asarray(P, float) / tolerance).astype(np.int64)
    _, node = np.unique(key, axis=0, return_inverse=True); node = node.ravel()
    Pn = np.zeros((node.max() + 1, 3)); cnt = np.zeros(node.max() + 1); np.add.at(Pn, node, P); np.add.at(cnt, node, 1)
    return Pn / cnt[:, None], node[T], node

def fill_small_holes(P, T, max_perimeter=0.3):
    """``P``, ``T`` with every closed boundary loop shorter than ``max_perimeter`` closed by a fan of triangles to its centre."""
    directed = set(); edges = _dd(int)
    for t in T:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            directed.add((a, b)); edges[(min(a, b), max(a, b))] += 1
    boundary = [e for e, c in edges.items() if c == 1]
    adj = _dd(list)
    for a, b in boundary: adj[a].append(b); adj[b].append(a)
    seen = set(); newP = [P]; newT = [T]; count = len(P); filled = 0
    for s in list(adj):
        if s in seen: continue
        comp = []; stack = [s]; seen.add(s)
        while stack:
            v = stack.pop(); comp.append(v)
            for u in adj[v]:
                if u not in seen: seen.add(u); stack.append(u)
        if len(comp) < 3 or any(len(adj[v]) != 2 for v in comp): continue
        loop = [comp[0]]; prev = None
        while True:                                                  # walk the loop in order
            nxt = [u for u in adj[loop[-1]] if u != prev]
            if not nxt or nxt[0] == loop[0]: break
            prev = loop[-1]; loop.append(nxt[0])
            if len(loop) > len(comp): break
        if len(loop) != len(comp): continue
        ring = P[loop]; perimeter = np.linalg.norm(ring - np.roll(ring, -1, axis=0), axis=1).sum()
        if perimeter > max_perimeter: continue
        centre = ring.mean(0); tris = []
        for i in range(len(loop)):
            a, b = loop[i], loop[(i + 1) % len(loop)]
            tris.append((b, a, count) if (a, b) in directed else (a, b, count))
        newP.append(centre[None]); newT.append(np.array(tris, np.int64)); count += 1; filled += 1
    return np.concatenate(newP), np.concatenate(newT), filled

def register_level(name, total, like='high'):
    """A level of detail of ``total`` triangles for the whole figure, with the deviation limits of ``like``."""
    import openglcontext_people.lod as lod, openglcontext_people.figure as fig
    lod.LEVELS[name] = total; fig.HAIR_ERROR[name] = fig.HAIR_ERROR[like]; fig.GARMENT_ERROR[name] = fig.GARMENT_ERROR[like]

def clean_boundary(P, T, min_angle=14.0, rounds=3, fragment=0.02, smooth=4):
    """The welded mesh without floating fragments (areas under ``fragment`` of the largest) or sliver triangles on its
    boundary (smallest angle under ``min_angle`` degrees), and with the boundary lines smoothed. Returns P, T, counts."""
    T = np.asarray(T, np.int64); dropped_frag = 0; dropped_sliver = 0
    def tri_areas(T): return 0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)
    # fragments
    parent = np.arange(len(P))
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for t in T:
        for a, b in ((t[0], t[1]), (t[1], t[2])): parent[find(a)] = find(b)
    root = np.array([find(t[0]) for t in T]); area = tri_areas(T)
    total = {r: area[root == r].sum() for r in np.unique(root)}; big = max(total.values())
    keep = np.array([total[r] >= fragment * big for r in root]); dropped_frag = int((~keep).sum()); T = T[keep]
    for _ in range(rounds):
        edges = _dd(int)
        for t in T:
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])): edges[(min(a, b), max(a, b))] += 1
        on_boundary = np.array([any(edges[(min(a, b), max(a, b))] == 1 for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))) for t in T])
        A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        def ang(u, v, w):
            a_, b_ = v - u, w - u; return np.degrees(np.arccos(np.clip((a_ * b_).sum(1) / np.maximum(np.linalg.norm(a_, axis=1) * np.linalg.norm(b_, axis=1), 1e-12), -1, 1)))
        smallest = np.minimum(np.minimum(ang(A, B, C), ang(B, C, A)), ang(C, A, B))
        bad = on_boundary & (smallest < min_angle); dropped_sliver += int(bad.sum())
        if not bad.any(): break
        T = T[~bad]
    # smooth the boundary lines
    edges = _dd(int)
    for t in T:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])): edges[(min(a, b), max(a, b))] += 1
    adj = _dd(list)
    for (a, b), c in edges.items():
        if c == 1: adj[a].append(b); adj[b].append(a)
    chain = [v for v, n in adj.items() if len(n) == 2]
    P = P.copy()
    for _ in range(smooth):
        Q = P.copy()
        for v in chain: Q[v] = 0.5 * P[v] + 0.25 * (P[adj[v][0]] + P[adj[v][1]])
        P = Q
    used = np.unique(T); remap = -np.ones(len(P), np.int64); remap[used] = np.arange(len(used))
    return P[used], remap[T], dict(fragments=dropped_frag, slivers=dropped_sliver)

def skin_from_views(skin, part, wsum, acc, saturate=0.35):
    """``skin`` with the texels the views saw (as skin) taking the photo's colour."""
    from scipy import ndimage as _nd
    seen = wsum > 0; photo = np.where(seen[:, :, None], acc / np.maximum(wsum, 1e-9)[:, :, None], 0)
    w = _nd.gaussian_filter(np.clip(wsum / saturate, 0, 1), 1.0) * seen
    img = np.asarray(skin.convert('RGB'), np.float32)
    return _Image.fromarray(np.clip(img * (1 - w[:, :, None]) + photo * w[:, :, None], 0, 255).astype(np.uint8), 'RGB')

def orient_triangles(P, T, body_pos):
    """``T`` with each triangle wound so its normal points away from the body; returns the triangles and how many were turned."""
    T = np.asarray(T).copy(); fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); cen = P[T].mean(1)
    away = cen - body_pos[_KD(body_pos).query(cen)[1]]
    flip = (fn * away).sum(1) < 0
    T[flip] = T[flip][:, [0, 2, 1]]
    return T, int(flip.sum())

# -- a fixed displacement added to the shaped base mesh (the face sculpt) ---------------------------------------------
from openglcontext_people.bodyshape import Shaper as _Shaper
FACE_DISP = {'idx': None, 'vec': None}
_shape_without_sculpt = _Shaper.shape

def _shape_with_sculpt(self, macros, details=None):
    p = _shape_without_sculpt(self, macros, details)
    if FACE_DISP['idx'] is not None: p[FACE_DISP['idx']] += FACE_DISP['vec']
    return p
_Shaper.shape = _shape_with_sculpt

def load_face_sculpt(path='face_disp.npz'):
    import os
    if os.path.exists(path):
        d = np.load(path); FACE_DISP['idx'], FACE_DISP['vec'] = d['idx'], d['vec']
