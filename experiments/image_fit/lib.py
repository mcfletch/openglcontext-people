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
