"""Aim the body's limbs along the photo's landmarks, then fit the cloth's scale and placement and a few body sliders."""
import json, sys, time, numpy as np
from scipy.spatial.transform import Rotation as R
from fit_scan import *

def arc(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c = a @ b
    if np.linalg.norm(v) < 1e-9: return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c)

import char
LM = json.load(open(char.get('landmarks')))[char.get('front_half')]
def aim_limbs(f, x):
    n = list(f.rig.names); h = f.heads
    def aim(up, lo, hd, t1, t2):
        iu, il, ih = (n.index(k) for k in (up, lo, hd))
        A = arc(h[il] - h[iu], t1); a = R.from_matrix(A).as_rotvec()
        B = arc(A @ (h[ih] - h[il]), t2); b = R.from_matrix(A.T @ B @ A).as_rotvec()
        return a, b
    out = x.copy()
    for side, ids, chain in (('left', (11, 13, 15), ('UpperArm', 'LowerArm', 'Hand')), ('right', (12, 14, 16), ('UpperArm', 'LowerArm', 'Hand')),
                             ('left', (23, 25, 27), ('UpperLeg', 'LowerLeg', 'Foot')), ('right', (24, 26, 28), ('UpperLeg', 'LowerLeg', 'Foot'))):
        p = [np.array(LM[i][:2]) for i in ids]
        d1, d2 = p[1] - p[0], p[2] - p[1]
        a, b = aim(side + chain[0], side + chain[1], side + chain[2], np.array([d1[0], -d1[1], 0.0]), np.array([d2[0], -d2[1], 0.0]))
        k1, k2 = ARMS.index(side + chain[0]), ARMS.index(side + chain[1])
        out[4 + 3 * k1: 7 + 3 * k1] = a; out[4 + 3 * k2: 7 + 3 * k2] = b
    return out

if __name__ == '__main__':
    m = ScanFit(); m.x = aim_limbs(m.f, m.x)
    pose_idx = np.arange(4, NV); free = np.setdiff1d(np.arange(len(m.x)), pose_idx)
    t = time.time()
    XSCALE = np.r_[0.1, 0.05, 0.1, 0.05, [0.3] * (3 * NB), 0.1, [0.3] * len(DETAILS), 0.1]
    STEP = np.r_[[1e-3] * 4, [2e-3] * (3 * NB), 3e-3, [0.04] * len(DETAILS), 0.02]
    def fun(v):
        x = m.x.copy(); x[free] = v; return m.res(x)
    def jac(v):
        f0 = fun(v); cols = []
        for i in range(len(v)):
            h = STEP[free[i]]; y = v.copy(); y[i] += h; cols.append((fun(y) - f0) / h)
        return np.stack(cols, 1)
    r = least_squares(fun, m.x[free], bounds=(m.lo[free], m.hi[free]), loss='soft_l1', jac=jac, x_scale=np.r_[0.1, 0.05, 0.1, 0.05, 0.1, [0.3] * len(DETAILS), 0.1][np.argsort(np.argsort(free))] if False else XSCALE[free], max_nfev=60)
    m.x[free] = r.x; np.save('aligned.npy', m.x)
    print('cost %.1f' % r.cost, 'scale %.3f d %s weight %.2f' % (m.x[0], m.x[1:4].round(3), m.x[NV]), dict(zip(DETAILS, m.x[NV + 1:].round(2))), '%.0fs' % (time.time() - t))
