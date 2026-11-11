"""Multi-view fit: one body shape and wardrobe, a pose and camera per view-group.

Groups: fb (front and back of the sheet, one pose, cameras at yaw 0 and 180), q (3/4 view, own pose and yaw),
s (side view, own pose and yaw).  Alternates fitting each group's pose and cameras with the shape fixed, then the
shape with every pose fixed."""
import json, os, sys, time, numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R
from lib import *

SPEC = dict(gender=1.0, age=0.6, weight=1.0, muscle=0.5, height=0.5, top='xshirt', bottom='trousers_wool_black',
            over='xvest', shoes='xoxford', hair='none')
SPEC.update(json.loads(os.environ.get('SPEC', '{}')))
EXTRA = ['xapron']
MACROS = ['age', 'weight', 'muscle', 'height', 'proportions']
DETAILS = ['stomach-pregnant-decr-incr', 'torso-scale-horiz-decr-incr',
           'measure-shoulder-dist-decr-incr', 'hip-scale-horiz-decr-incr', 'hip-scale-depth-decr-incr',
           'head-fat-decr-incr', 'head-scale-horiz-decr-incr', 'measure-neck-circ-decr-incr',
           'measure-upperarm-length-decr-incr', 'measure-lowerarm-length-decr-incr',
           'measure-upperleg-height-decr-incr', 'measure-lowerleg-height-decr-incr', 'hand-scale-decr-incr',
           'foot-scale-decr-incr', 'buttocks-volume-decr-incr']
NS = len(MACROS) + len(DETAILS)
NP = 3 * len(POSE)
H, W = 832, 1216; MID = W // 2

# ---- targets ---------------------------------------------------------------------------------------------
def prepare(l):
    """Distance maps and sample points for one label image."""
    m = ndi.binary_opening(l != 0, iterations=2)
    out_dt = ndi.distance_transform_edt(~m)
    edge = m & ~ndi.binary_erosion(m)
    ys, xs = np.nonzero(edge); contour = np.stack([xs, ys], 1)[::5].astype(float)
    iy, ix = np.nonzero(ndi.binary_erosion(m, iterations=6)); inner = np.stack([ix, iy], 1)[::37].astype(float)
    classes = {}
    for c in range(1, 7):
        mc = l == c
        if mc.sum() < 50: continue
        iy, ix = np.nonzero(ndi.binary_erosion(mc, iterations=3))
        loose = mc | (l == 5) if c == 6 else mc
        classes[c] = (np.stack([ix, iy], 1)[::23].astype(float), ndi.distance_transform_edt(~mc), ndi.distance_transform_edt(~loose))
    return dict(dt=out_dt, contour=contour, inner=inner, classes=classes)

full = np.load('labels.npy')
def half(sl, merge=False):
    l = np.zeros_like(full); l[:, sl] = full[:, sl]
    if merge: l[l == 4] = 3
    return l
LABELS = {'front': half(slice(0, MID)), 'back': half(slice(MID, W), True),
          'q': np.load('q_labels.npy'), 's': np.load('s_labels.npy')}
TG = {k: prepare(v) for k, v in LABELS.items()}
LM = {'front': json.load(open('pose2d.json'))['front'], 'back': json.load(open('pose2d.json'))['back'],
      'q': json.load(open('q_pose.json')), 's': None}
JOINTS = {13: 'leftLowerArm', 14: 'rightLowerArm', 15: 'leftHand', 16: 'rightHand',
          25: 'leftLowerLeg', 26: 'rightLowerLeg', 27: 'leftFoot', 28: 'rightFoot'}
LMW = {'front': 3.0, 'back': 3.0, 'q': 1.0, 's': 0.0}

PRIOR = np.array([0.3, 0.3, 0.6, 0.6, 0.4, 0.4, 0.3, 0.3, 0.6, 0.6, 1.0, 1.0, 1.0, 0.8, 0.8])[:, None] * np.ones(3)
for b in ('leftUpperLeg', 'rightUpperLeg'): PRIOR[POSE.index(b)] *= [1, 4, 1]
for b in ('leftLowerLeg', 'rightLowerLeg'): PRIOR[POSE.index(b)] *= [1, 5, 5]
for b in ('spine', 'chest'): PRIOR[POSE.index(b)] *= [1, 2, 1]
PRIOR = PRIOR.ravel()

def arc(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c = a @ b
    if np.linalg.norm(v) < 1e-9: return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)

class Cam3:
    def __init__(self, s, tx, ty, yaw): self.s, self.tx, self.ty, self.yaw = s, tx, ty, yaw
    def project(self, P):
        c, s_ = np.cos(self.yaw), np.sin(self.yaw)
        return np.stack([self.s * (P[:, 0] * c + P[:, 2] * s_) + self.tx, self.ty - self.s * P[:, 1]], 1)
    def depth(self, P):
        c, s_ = np.cos(self.yaw), np.sin(self.yaw)
        return -P[:, 0] * s_ + P[:, 2] * c

GROUPS = {'fb': ['front', 'back'], 'q': ['q'], 's': ['s']}
CAM0 = {'fb': [453, 358, 815, 453, 873, 815], 'q': [453, 600, 815, 0.96], 's': [453, 610, 815, -1.57]}
CAMLO = {'fb': [300, 200, 700, 300, 700, 700], 'q': [300, 350, 700, 0.3], 's': [300, 350, 700, -1.9]}
CAMHI = {'fb': [600, 500, 900, 600, 1000, 900], 'q': [600, 850, 900, 1.5], 's': [600, 850, 900, -1.2]}

class Multi:
    def __init__(self):
        self.f = make(SPEC, EXTRA)
        self.shape = np.array([0.6, 0.98, 0.5, 0.5, 0.5] + [0.0] * len(DETAILS))
        self.slo = np.array([0] * 5 + [-0.7] * len(DETAILS), float); self.shi = np.array([1] * 5 + [0.7] * len(DETAILS), float)
        self.slo[3], self.shi[3] = 0.4999, 0.5001      # height is the cameras' scale
        self.slo[5 + DETAILS.index('hand-scale-decr-incr')] = 0.0
        self.block = {g: np.r_[CAM0[g], np.zeros(NP)] for g in GROUPS}
        self._key = None; self.sample = None; self.groups = None
        self.apply_shape(self.shape)
        self.init_arms()

    def apply_shape(self, shape):
        key = tuple(np.round(shape, 9))
        if key != self._key:
            self.f.reshape(Macros(gender=1.0, african=0.0, asian=0.0, caucasian=1.0, **dict(zip(MACROS, shape[:5]))), dict(zip(DETAILS, shape[5:])))
            self._key = key

    def init_arms(self):
        """Arms along the landmarks in the sheet, hanging in the other views."""
        n = self.f.rig.names; h = self.f.heads
        def aim(side, t1, t2):
            up, lo, hd = (n.index(side + k) for k in ('UpperArm', 'LowerArm', 'Hand'))
            A = arc(h[lo] - h[up], t1); a = R.from_matrix(A).as_rotvec()
            B = arc(A @ (h[hd] - h[lo]), t2); b = R.from_matrix(A.T @ B @ A).as_rotvec()
            return a, b
        lm = LM['front']
        for side, ids in (('left', (11, 13, 15)), ('right', (12, 14, 16))):
            p = [np.array(lm[i][:2]) for i in ids]
            d1, d2 = p[1] - p[0], p[2] - p[1]
            a, b = aim(side, np.array([d1[0], -d1[1], 0.0]), np.array([d2[0], -d2[1], 0.0]))
            self.set_rot('fb', side + 'UpperArm', a); self.set_rot('fb', side + 'LowerArm', b)
            for g in ('q', 's'):
                a, b = aim(side, np.array([0.0, -1.0, 0.1]), np.array([0.0, -1.0, 0.35]))
                self.set_rot(g, side + 'UpperArm', a); self.set_rot(g, side + 'LowerArm', b)

    def set_rot(self, g, bone, v):
        k = len(CAM0[g]) + 3 * POSE.index(bone); self.block[g][k:k + 3] = v

    def pose_of(self, g, vec):
        rot = vec[len(CAM0[g]):].reshape(-1, 3); return dict(zip(POSE, rot))

    def cams_of(self, g, vec):
        if g == 'fb': return {'front': Cam3(*vec[0:3], 0.0), 'back': Cam3(*vec[3:6], np.pi)}
        return {g: Cam3(*vec[:4])}

    def skin(self, g, vec):
        pose = self.pose_of(g, vec)
        parts = posed_parts(self.f, pose)
        f = self.f
        rot = np.tile([0, 0, 0, 1.0], (len(f.rig.names), 1))
        for bone, v in pose.items(): rot[f.rig.names.index(bone)] = rotvec_quat(np.asarray(v, float))
        p = Pose(f.rig, f.heads, rot, f.rest)
        J = np.einsum('bij,bj->bi', p.rotation, f.heads) + p.offset
        return parts, np.concatenate([q for _, q in parts]), J

    def setup_groups(self, parts):
        if self.groups is not None: return
        self.groups = {}; self.hand = None; start = 0
        names = self.f.rig.names
        hb = [i for i, n in enumerate(names) if any(k in n for k in ('Hand', 'Index', 'Middle', 'Ring', 'Little', 'Thumb'))]
        for part, Q in parts:
            c = CLS[part.name]; idx = np.arange(start, start + len(Q)); start += len(Q)
            self.groups.setdefault(c, []).append(idx)
            if part.name == 'body':
                w = np.zeros(len(Q))
                for k in range(part.bones.shape[1]): w += part.weights[:, k] * np.isin(part.bones[:, k], hb)
                self.hand = idx[w > 0.6]
        self.groups = {c: np.concatenate(v) for c, v in self.groups.items()}
        self.sample = np.random.default_rng(0).choice(start, 9000, replace=False)

    def view_res(self, view, cam, P, J):
        tg = TG[view]; res = []
        q = cam.project(P[self.sample])
        res.append(ndi.map_coordinates(tg['dt'], [np.clip(q[:, 1], 0, H - 1), np.clip(q[:, 0], 0, W - 1)], order=1) / 10.0)
        tree = cKDTree(cam.project(P[::2]))
        res.append(np.maximum(tree.query(tg['contour'])[0] - 2.0, 0) / 10.0)
        res.append(np.maximum(tree.query(tg['inner'])[0] - 9.0, 0) / 10.0)
        for c, (inner, dt_in, dt_loose) in tg['classes'].items():
            if c in self.groups:
                res.append(np.maximum(cKDTree(cam.project(P[self.groups[c]])).query(inner)[0] - 7.0, 0) / 10.0 * 0.7)
        if 1 in tg['classes']:
            hv = cam.project(P[self.hand])
            res.append(ndi.map_coordinates(tg['classes'][1][1], [np.clip(hv[:, 1], 0, H - 1), np.clip(hv[:, 0], 0, W - 1)], order=1) / 10.0 * 1.5)
        if 6 in tg['classes']:
            fv = cam.project(P[self.groups[6]])
            res.append(ndi.map_coordinates(tg['classes'][6][2], [np.clip(fv[:, 1], 0, H - 1), np.clip(fv[:, 0], 0, W - 1)], order=1) / 10.0)
        if LMW[view] and LM[view] is not None:
            for k, bone in JOINTS.items():
                if LM[view][k][3] > 0.3:
                    qj = cam.project(J[self.f.rig.names.index(bone)][None])[0]
                    res.append((qj - np.array(LM[view][k][:2])) / 20.0 * LMW[view])
        return res

    def group_res(self, g, vec):
        parts, P, J = self.skin(g, vec); self.setup_groups(parts)
        cams = self.cams_of(g, vec); res = []
        for view in GROUPS[g]: res += self.view_res(view, cams[view], P, J)
        res.append(vec[len(CAM0[g]):] * PRIOR)
        return np.concatenate(res)

    def all_res(self, shape):
        self.apply_shape(shape); res = []
        for g in GROUPS: res.append(self.group_res(g, self.block[g]))
        res.append(shape[5:] * 0.5)
        res.append((shape[:5] - np.array([0.5, 1.0, 0.5, 0.5, 0.5])) * np.array([0.5, 0, 0.5, 0.2, 0.5]))
        return np.concatenate(res)

    def fit_group(self, g, iters):
        lo = np.r_[CAMLO[g], [-3.3] * NP]; hi = np.r_[CAMHI[g], [3.3] * NP]
        x0 = np.clip(self.block[g], lo + 1e-9, hi - 1e-9)
        r = least_squares(lambda v: self.group_res(g, v), x0, bounds=(lo, hi), loss='soft_l1', diff_step=1e-3,
                          x_scale=np.r_[[20] * len(CAM0[g]), [0.3] * NP], max_nfev=iters)
        self.block[g] = r.x; return r.cost

    STEP = np.r_[[2e-3] * 5, [0.04] * len(DETAILS)]

    def shape_jac(self, shape):
        """Forward differences with absolute steps: the shaper ignores a detail slider within 1e-3 of zero, so a
        relative step from zero changes nothing."""
        f0 = self.all_res(shape); cols = []
        for i in range(len(shape)):
            s = shape.copy(); h = self.STEP[i] if shape[i] + self.STEP[i] <= self.shi[i] else -self.STEP[i]
            s[i] += h; cols.append((self.all_res(s) - f0) / h)
        return np.stack(cols, 1)

    def fit_shape(self, iters):
        r = least_squares(self.all_res, self.shape, bounds=(self.slo, self.shi), loss='soft_l1', jac=self.shape_jac,
                          x_scale='jac', max_nfev=iters)
        self.shape = r.x; self.apply_shape(self.shape); return r.cost

    def save(self, name):
        np.savez(name, shape=self.shape, **{g: b for g, b in self.block.items()})

    def load(self, name):
        d = np.load(name); sh = d['shape']
        if len(sh) != NS: sh = np.delete(sh, 7)
        self.shape = np.clip(sh, self.slo, self.shi); self.apply_shape(self.shape)
        for g in GROUPS: self.block[g] = d[g]

if __name__ == '__main__':
    m = Multi(); t = time.time()
    if os.environ.get('LOAD'): m.load(os.environ['LOAD'] + '.npz')
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    for r in range(rounds):
        for g in GROUPS:
            c = m.fit_group(g, 40 if r else 60); print('round %d group %s cost %.1f  (%.0fs)' % (r, g, c, time.time() - t), flush=True)
        c = m.fit_shape(40); print('round %d shape cost %.1f (%.0fs)' % (r, c, time.time() - t), flush=True)
        m.save(os.environ.get('OUT', 'multi'))
    for n, v in zip(MACROS + DETAILS, m.shape): print('%-40s %.3f' % (n, v))
