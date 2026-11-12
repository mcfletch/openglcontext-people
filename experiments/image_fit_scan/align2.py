"""Limb directions from the cloth's own sleeves and boots, then scale/placement and body sliders."""
import time, numpy as np
from align import *

def slope(a, b):
    """Least-squares line b = k*a + c over the points: returns k."""
    A = np.c_[a, np.ones_like(a)]; return np.linalg.lstsq(A, b, rcond=None)[0][0]

def cloth_aims(Cm, f):
    n = list(f.rig.names); h = f.heads; aims = {}
    for side, sg in (('left', 1.0), ('right', -1.0)):
        S, Wr = h[n.index(side.capitalize() if False else side + 'UpperArm')], h[n.index(side + 'Hand')]
        xs = S[0] * sg + 0.09
        sel = (sg * Cm[:, 0] > xs) & (Cm[:, 1] > Wr[1] - 0.08) & (Cm[:, 1] < S[1] + 0.15)
        X = sg * Cm[sel, 0]; Y = Cm[sel, 1]; Z = Cm[sel, 2]
        xe = X.max(); xm = xs + 0.45 * (xe - xs)
        for name, lo, hi in (('upper', xs, xm), ('lower', xm, xe)):
            k = (X >= lo) & (X <= hi)
            dy = slope(X[k], Y[k]); dz = slope(X[k], Z[k])
            aims[side + name + 'arm'] = np.array([sg, dy, dz])             # direction of travel outward along the sleeve
        knee_y = h[n.index(side + 'LowerLeg')][1]
        sel = (sg * Cm[:, 0] > 0.0) & (Cm[:, 1] > 0.05) & (Cm[:, 1] < min(0.42, knee_y - 0.03))          # the boot
        Y = Cm[sel, 1]; X = Cm[sel, 0]; Z = Cm[sel, 2]
        aims[side + 'lowerleg'] = np.array([-slope(Y, X), -1.0, -slope(Y, Z)])
        knee = h[n.index(side + 'LowerLeg')][1]
        kx = np.polyval(np.polyfit(Y, X, 1), knee); kz = np.polyval(np.polyfit(Y, Z, 1), knee)
        hip = h[n.index(side + 'UpperLeg')]
        aims[side + 'upperleg'] = np.array([kx, knee, kz]) - hip
    return aims

def aim_from_cloth(f, x, aims):
    n = list(f.rig.names); h = f.heads; out = x.copy()
    for side in ('left', 'right'):
        for up, lo, hd, a1, a2 in ((side + 'UpperArm', side + 'LowerArm', side + 'Hand', aims[side + 'upperarm'], aims[side + 'lowerarm']),
                                   (side + 'UpperLeg', side + 'LowerLeg', side + 'Foot', aims[side + 'upperleg'], aims[side + 'lowerleg'])):
            iu, il, ih = (n.index(k) for k in (up, lo, hd))
            A = arc(h[il] - h[iu], a1); a = R.from_matrix(A).as_rotvec()
            B = arc(A @ (h[ih] - h[il]), a2); b = R.from_matrix(A.T @ B @ A).as_rotvec()
            k1, k2 = ARMS.index(up), ARMS.index(lo)
            out[4 + 3 * k1: 7 + 3 * k1] = a; out[4 + 3 * k2: 7 + 3 * k2] = b
    return out

if __name__ == '__main__':
    m = ScanFit(); x = np.load('aligned.npy'); s, d = x[0], x[1:4]; m.x[NV:] = np.r_[char.get('weight0'), np.zeros(len(DETAILS)), char.get('height0') + 0.1]
    aims = cloth_aims(C * s + d, m.f)
    for k, v in aims.items(): print(k, (v / np.linalg.norm(v)).round(2))
    m.x = aim_from_cloth(m.f, m.x, aims); m.x[0], m.x[1:4] = s, d
    m.lo[NV], m.hi[NV] = char.get('weight_bounds'); m.x[NV] = char.get('weight0')
    pose_idx = np.arange(4, NV); free = np.setdiff1d(np.arange(len(m.x)), pose_idx)
    XSCALE = np.r_[0.1, 0.05, 0.1, 0.05, [0.3] * (3 * NB), 0.1, [0.3] * len(DETAILS), 0.1]
    STEP = np.r_[[1e-3] * 4, [2e-3] * (3 * NB), 3e-3, [0.04] * len(DETAILS), 0.02]
    def fun(v):
        y = m.x.copy(); y[free] = v; return m.res(y)
    def jac(v):
        f0 = fun(v); cols = []
        for i in range(len(v)):
            h = STEP[free[i]]; y = v.copy(); y[i] += h; cols.append((fun(y) - f0) / h)
        return np.stack(cols, 1)
    r = least_squares(fun, m.x[free], bounds=(m.lo[free], m.hi[free]), loss='soft_l1', jac=jac, x_scale=np.r_[0.1, 0.05, 0.1, 0.05, 0.1, [0.3] * len(DETAILS), 0.1][np.argsort(np.argsort(free))] if False else XSCALE[free], max_nfev=60)
    m.x[free] = r.x
    r = least_squares(fun, m.x[free], bounds=(m.lo[free], m.hi[free]), loss='soft_l1', jac=jac, x_scale=np.r_[0.1, 0.05, 0.1, 0.05, 0.1, [0.3] * len(DETAILS), 0.1][np.argsort(np.argsort(free))] if False else XSCALE[free], max_nfev=60); m.x[free] = r.x; np.save('aligned5.npy', m.x)
    print('cost %.1f' % r.cost, 'scale %.3f d %s weight %.2f height %.2f' % (m.x[0], m.x[1:4].round(3), m.x[NV], m.x[-1]))
