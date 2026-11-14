"""Fit a MakeHuman body (arm pose, a few shape sliders) and a similarity transform of a scanned garment mesh together:
cloth vertices lie near the body, body vertices under the cloth do not come through it."""
import sys, time, numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from lib import *
import char

import os
CLOTH = os.environ.get('CLOTH', 'base.glb')
C, UV, T, IMG = load_glb_mesh(CLOTH)
# vertex normals of the cloth (area weighted), outward as TRELLIS wrote them
fn = np.cross(C[T[:, 1]] - C[T[:, 0]], C[T[:, 2]] - C[T[:, 0]]); CN = np.zeros_like(C)
for k in range(3): np.add.at(CN, T[:, k], fn)
CN /= np.maximum(np.linalg.norm(CN, axis=1, keepdims=True), 1e-12)
rng = np.random.default_rng(0)
CS = rng.choice(len(C), min(6000, len(C)), replace=False)
ctree = cKDTree(C)

ARMS = ['leftUpperArm', 'rightUpperArm', 'leftLowerArm', 'rightLowerArm', 'leftUpperLeg', 'rightUpperLeg', 'leftLowerLeg', 'rightLowerLeg']
NB = len(ARMS); NV = 4 + 3 * NB
MACROS = ['age', 'weight', 'muscle', 'height', 'proportions']
DETAILS = ['torso-scale-horiz-decr-incr', 'measure-shoulder-dist-decr-incr', 'hip-scale-horiz-decr-incr',
           'measure-upperarm-length-decr-incr', 'measure-lowerarm-length-decr-incr',
           'measure-upperleg-height-decr-incr', 'measure-lowerleg-height-decr-incr',
           'buttocks-volume-decr-incr', 'hip-scale-depth-decr-incr', 'torso-scale-vert-decr-incr'] + char.get('extra_details')
HEAD_ABOVE_COLLAR = char.get('head_above_collar')
SPEC = dict(gender=char.get('gender'), age=char.get('age'), weight=char.get('weight0'), muscle=char.get('muscle'), height=char.get('height0'), top='none', bottom='none', over='none', shoes='none', hair='none')

class ScanFit:
    def __init__(self):
        self.f = make(SPEC)
        self.body = next(p for p in self.f.parts if p.name == 'body')
        self.sel = rng.choice(len(self.body.rest_positions), 5000, replace=False)
        names = list(self.f.rig.names); bones = [i for i, n in enumerate(names) if any(k in n.lower() for k in ('head', 'neck', 'jaw', 'hand', 'thumb', 'index', 'middle', 'ring', 'little', 'foot', 'toe'))]
        w = np.zeros(len(self.body.rest_positions))
        for k in range(self.body.bones.shape[1]): w += self.body.weights[:, k] * np.isin(self.body.bones[:, k], bones)
        self.covered = (w < 0.5)[self.sel]                  # the body under the clothes: not head, neck, hands or feet
        s0 = char.get('scale0')
        self.x = np.r_[s0, 0.0, -float(C[:, 1].min()) * s0 + 0.02, 0.0, np.zeros(3 * NB), char.get('weight0'), np.zeros(len(DETAILS)), char.get('height0')]
        self.lo = np.r_[char.get('scale_bounds')[0], -0.3, -0.5, -0.3, [-2.0] * (3 * NB), 0.0, [-0.7] * len(DETAILS), 0.0]
        self.hi = np.r_[char.get('scale_bounds')[1], 0.3, 1.5, 0.3, [2.0] * (3 * NB), 1.0, [0.7] * len(DETAILS), 1.0]
        self._key = None
    def shape(self, x):
        key = tuple(np.round(x[NV:], 9))
        if key != self._key:
            self.f.reshape(Macros(gender=char.get('gender'), african=0.0, asian=0.0, caucasian=1.0, age=char.get('age'), weight=x[NV], muscle=char.get('muscle'), height=x[-1], proportions=0.5),
                           dict(zip(DETAILS, x[NV + 1:-1])))
            self.body = next(p for p in self.f.parts if p.name == 'body'); self._key = key
    def posed(self, x):
        self.shape(x)
        pose = {b: x[4 + 3 * i: 7 + 3 * i] for i, b in enumerate(ARMS)}
        rot = np.tile([0, 0, 0, 1.0], (len(self.f.rig.names), 1))
        for bone, v in pose.items(): rot[self.f.rig.names.index(bone)] = rotvec_quat(np.asarray(v, float))
        p = Pose(self.f.rig, self.f.heads, rot, self.f.rest)
        P = p.skin(self.body.rest_positions, self.body.bones, self.body.weights, self.body.rest_normals)[0]
        return P, p
    def res(self, x):
        s, d = x[0], x[1:4]
        P, _ = self.posed(x)
        Bs = P[self.sel]
        # body in the cloth's own frame
        Bc = (Bs - d) / s
        dist, idx = ctree.query(Bc)
        dist = dist * s
        near = dist < char.get('near_reach')                   # body under the cloth; head, hands and the bare neck are further
        if char.get('covered_mask'): near = near & self.covered
        signed = ((Bc - C[idx]) * CN[idx]).sum(1) * s         # > 0: the body is outside the cloth's surface
        r_poke = np.where(near, np.maximum(signed + 0.004, 0.0), 0.0) / 0.01
        r_fill = np.where(near, np.maximum(dist - 0.025, 0.0), 0.0) / 0.03
        btree = cKDTree(P)
        dc = btree.query(C[CS] * s + d)[0]
        r_cloth = np.maximum(dc - 0.03, 0.0) / 0.03
        r_prior = np.r_[(x[NV + 1:-1]) * 0.3, (x[NV] - char.get('weight0')) * 0.5]
        # the head and neck above the collar are 13% of the figure's height in the photo
        top, floor, collar = P[:, 1].max(), P[:, 1].min(), np.percentile(C[:, 1], 99.5) * s + d[1]
        r_head = np.array([((top - collar) / (top - floor) - HEAD_ABOVE_COLLAR) / 0.01 * 3.0])
        r_floor = np.array([(C[:, 1].min() * s + d[1] - P[:, 1].min()) / 0.01 * 2.0])        # the scan stands on the floor the body does
        return np.concatenate([r_poke * 2.0, r_fill, r_cloth, r_prior, r_head, r_floor])
    def fit(self, iters=60):
        STEP = np.r_[[1e-3] * 4, [2e-3] * (3 * NB), 3e-3, [0.04] * len(DETAILS), 3e-3]
        def jac(x):
            f0 = self.res(x); cols = []
            for i in range(len(x)):
                h = STEP[i] if x[i] + STEP[i] <= self.hi[i] else -STEP[i]
                y = x.copy(); y[i] += h; cols.append((self.res(y) - f0) / h)
            return np.stack(cols, 1)
        r = least_squares(self.res, self.x, bounds=(self.lo, self.hi), loss='soft_l1', jac=jac, x_scale='jac', max_nfev=iters)
        self.x = r.x; return r.cost

if __name__ == '__main__':
    m = ScanFit(); t = time.time()
    print('start', m.res(m.x).shape, (m.res(m.x) ** 2).sum())
    for k in range(4):
        c = m.fit(30); print('round', k, 'cost %.1f' % c, '%.0fs' % (time.time() - t), 'scale %.3f d %s' % (m.x[0], m.x[1:4].round(3)), flush=True)
        np.save('scanfit.npy', m.x)
    print('weight %.2f' % m.x[NV], dict(zip(DETAILS, m.x[NV + 1:-1].round(2))), 'height %.2f' % m.x[-1])
