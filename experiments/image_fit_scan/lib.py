"""Experiment harness: a dressed opengl_people figure driven by a flat parameter vector, projected into the sheet's views."""
import numpy as np
from dataclasses import dataclass
from opengl_people.generate import build_figure
from opengl_people.bodyshape import Macros
from opengl_people.figure import Figure
from opengl_people.rigging import Pose, _rotation_matrices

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
    f.dress({k: v for k, v in f.outfit.items() if k != 'eyes'} | {'eyes': 'brown'}, None)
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
from opengl_people import wardrobe
from opengl_people.clothing import Garment
from opengl_people.materials import cloth_texture
from opengl_people.tailoring import cut_at, cut_below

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

from opengl_people.tailoring import keep_triangles, METRES_PER_UNIT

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
from opengl_people.tailoring import attachment as _attachment
from opengl_people.clothing import GroupMesh as _GroupMesh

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
