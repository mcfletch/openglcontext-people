"""Fitting a MakeHuman body, its arm and leg pose and a similarity transform to a garment scan.

The objective is that of ``image_fit_scan/fit_scan.py``: body vertices under the cloth do not come through it, the cloth is not far from the body
it covers, the cloth's vertices lie near the body, the shape sliders stay near their priors, the head is the share of the figure's height the
photograph has above the collar, and the scan stands on the floor the body does.  Every setting is an argument.

    fit = Fit(P, T, Settings(gender=1.0, muscle=0.7)); fit.run()      fit.x is the vector ``dress.py`` reads; fit.report() the cost of each term
"""
from __future__ import annotations

import os, sys
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

FIT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'image_fit_scan')
if FIT not in sys.path: sys.path.insert(0, FIT)
from lib import make, rotvec_quat                      # noqa: E402  (the experiment harness, on the path above)
from openglcontext_people.bodyshape import Macros               # noqa: E402
from openglcontext_people.rigging import Pose                   # noqa: E402

LIMBS = ['leftUpperArm', 'rightUpperArm', 'leftLowerArm', 'rightLowerArm', 'leftUpperLeg', 'rightUpperLeg', 'leftLowerLeg', 'rightLowerLeg']
DETAILS = ['torso-scale-horiz-decr-incr', 'measure-shoulder-dist-decr-incr', 'hip-scale-horiz-decr-incr', 'measure-upperarm-length-decr-incr',
           'measure-lowerarm-length-decr-incr', 'measure-upperleg-height-decr-incr', 'measure-lowerleg-height-decr-incr', 'buttocks-volume-decr-incr',
           'hip-scale-depth-decr-incr', 'torso-scale-vert-decr-incr']
#: The direction (across, down) of an arm with no sleeve to follow, and how far in radians each arm bone may turn from where it starts:
#: a sleeve's axis or the hanging direction fixes the arm, and a larger turn is the fit folding the arm onto the chest.
RELAXED = (0.7, 0.7)
HANG = 0.6
POSE = 4                                  # the vector: scale, translation (3), then three numbers a limb bone, then weight, details, height
NV = POSE + 3 * len(LIMBS)


@dataclass
class Settings:
    """What the fit is told about the figure; each has a default that suits no one in particular."""
    gender: float = 0.5
    age: float = 0.5
    muscle: float = 0.5
    weight0: float = 0.5
    weight_bounds: tuple = (0.0, 1.0)
    height0: float = 0.5
    scale0: float = 1.7
    scale_bounds: tuple = (0.8, 2.6)
    head_above_collar: float = 0.13
    near_reach: float = 0.25
    detail_bound: float = 0.7
    pose_prior: float = 6.0                   # weight on how far a limb turns from its starting pose, in radians: the garment has to ask for a pose
    arm_bound: float = 1.6
    leg_bound: float = 1.0
    extra_details: tuple = ()
    head_top: float | None = None             # where the person's head top and feet are, in the scan's units, from the photographs (see ``anchors``)
    feet: float | None = None
    hair_allowance: float = 0.08              # the share of the height by which the photographed head top may stand above the bald body's

    def details(self) -> list:
        return DETAILS + list(self.extra_details)


class Fit:
    """A body fitted to the garment vertices ``P`` (triangles ``T``, wound outward) by least squares."""

    def __init__(self, P: np.ndarray, T: np.ndarray, settings: Settings, seed: int = 0) -> None:
        self.s = settings; self.C = np.asarray(P, float); self.T = np.asarray(T)
        fn = np.cross(self.C[self.T[:, 1]] - self.C[self.T[:, 0]], self.C[self.T[:, 2]] - self.C[self.T[:, 0]]); self.CN = np.zeros_like(self.C)
        for k in range(3): np.add.at(self.CN, self.T[:, k], fn)
        self.CN /= np.maximum(np.linalg.norm(self.CN, axis=1, keepdims=True), 1e-12)
        rng = np.random.default_rng(seed); self.CS = rng.choice(len(self.C), min(6000, len(self.C)), replace=False); self.tree = cKDTree(self.C)
        self.details = settings.details()
        spec = dict(gender=settings.gender, age=settings.age, weight=settings.weight0, muscle=settings.muscle, height=settings.height0, top='none', bottom='none', over='none', shoes='none', hair='none')
        self.figure = make(spec); self.body = next(p for p in self.figure.parts if p.name == 'body')
        self.sel = rng.choice(len(self.body.rest_positions), 5000, replace=False)
        names = list(self.figure.rig.names); away = [i for i, n in enumerate(names) if any(k in n.lower() for k in ('head', 'neck', 'jaw', 'hand', 'thumb', 'index', 'middle', 'ring', 'little', 'foot', 'toe'))]
        w = np.zeros(len(self.body.rest_positions))
        for k in range(self.body.bones.shape[1]): w += self.body.weights[:, k] * np.isin(self.body.bones[:, k], away)
        self.covered = (w < 0.5)[self.sel]                  # the body under the clothes: not head, neck, hands or feet
        nd = len(self.details); self.nd = nd
        s0 = settings.scale0; y0 = -float(self.C[:, 1].min()) * s0 + 0.02
        if settings.feet is not None and settings.head_top is not None: s0 = 1.7 / max(settings.head_top - settings.feet, 1e-6); y0 = -settings.feet * s0
        self.x = np.r_[s0, 0.0, y0, 0.0, np.zeros(3 * len(LIMBS)), settings.weight0, np.zeros(nd), settings.height0]
        limb = np.r_[[settings.arm_bound] * 12, [settings.leg_bound] * 12]
        self.lo = np.r_[settings.scale_bounds[0], -0.3, -0.5, -0.3, -limb, settings.weight_bounds[0], [-settings.detail_bound] * nd, 0.0]
        self.hi = np.r_[settings.scale_bounds[1], 0.3, 1.5, 0.3, limb, settings.weight_bounds[1], [settings.detail_bound] * nd, 1.0]
        self.pose0 = np.zeros(3 * len(LIMBS)); self._key = None

    # -- the body at x -------------------------------------------------------------------------------------------------------------------
    def shape(self, x: np.ndarray) -> None:
        key = tuple(np.round(x[NV:], 9))
        if key != self._key:
            s = self.s
            self.figure.reshape(Macros(gender=s.gender, african=0.0, asian=0.0, caucasian=1.0, age=s.age, weight=x[NV], muscle=s.muscle, height=x[-1], proportions=0.5), dict(zip(self.details, x[NV + 1:-1])))
            self.body = next(p for p in self.figure.parts if p.name == 'body'); self._key = key

    def posed(self, x: np.ndarray):
        self.shape(x); rot = np.tile([0, 0, 0, 1.0], (len(self.figure.rig.names), 1))
        for i, bone in enumerate(LIMBS): rot[self.figure.rig.names.index(bone)] = rotvec_quat(np.asarray(x[POSE + 3 * i: POSE + 3 + 3 * i], float))
        pose = Pose(self.figure.rig, self.figure.heads, rot, self.figure.rest)
        return pose.skin(self.body.rest_positions, self.body.bones, self.body.weights, self.body.rest_normals)[0], pose

    # -- residuals -----------------------------------------------------------------------------------------------------------------------
    def terms(self, x: np.ndarray) -> dict[str, np.ndarray]:
        s, d = x[0], x[1:4]; P, _ = self.posed(x); Bc = (P[self.sel] - d) / s
        dist, idx = self.tree.query(Bc); dist = dist * s
        near = (dist < self.s.near_reach) & self.covered
        signed = ((Bc - self.C[idx]) * self.CN[idx]).sum(1) * s                 # > 0: the body is outside the cloth's surface
        dc = cKDTree(P).query(self.C[self.CS] * s + d)[0]
        top, floor = P[:, 1].max(), P[:, 1].min(); height = top - floor
        if self.s.head_top is not None and self.s.feet is not None:
            head = np.array([max(0.0, (self.s.head_top * s + d[1] - top) - self.s.hair_allowance * height) / 0.01 + max(0.0, top - (self.s.head_top * s + d[1])) / 0.01])
            foot = np.array([(self.s.feet * s + d[1] - floor) / 0.01 * 2.0])
        else:
            collar = np.percentile(self.C[:, 1], 99.5) * s + d[1]
            head = np.array([((top - collar) / height - self.s.head_above_collar) / 0.01 * 3.0]); foot = np.array([(self.C[:, 1].min() * s + d[1] - floor) / 0.01 * 2.0])
        return {'poke': np.where(near, np.maximum(signed + 0.004, 0.0), 0.0) / 0.01 * 2.0,
                'fill': np.where(near, np.maximum(dist - 0.025, 0.0), 0.0) / 0.03,
                'cloth': np.maximum(dc - 0.03, 0.0) / 0.03,
                'prior': np.r_[x[NV + 1:-1] * 0.3, (x[NV] - self.s.weight0) * 0.5],
                'pose': (x[POSE:NV] - self.pose0) * self.s.pose_prior,
                'head': head, 'floor': foot}

    def residual(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate(list(self.terms(x).values()))

    def report(self, x: np.ndarray | None = None) -> dict[str, float]:
        """The root mean square of each residual term, and the total cost."""
        t = self.terms(self.x if x is None else x); out = {k: float(np.sqrt((v ** 2).mean())) for k, v in t.items()}
        out['cost'] = float(0.5 * sum((v ** 2).sum() for v in t.values())); return out

    # -- the fit -------------------------------------------------------------------------------------------------------------------------
    def optimise(self, free: np.ndarray, iterations: int = 40) -> float:
        step = np.r_[[1e-3] * 4, [2e-3] * (3 * len(LIMBS)), 3e-3, [0.04] * self.nd, 0.02]; scale = np.r_[0.1, 0.05, 0.1, 0.05, [0.3] * (3 * len(LIMBS)), 0.1, [0.3] * self.nd, 0.1]
        def fun(v): y = self.x.copy(); y[free] = v; return self.residual(y)
        def jac(v):
            f0 = fun(v); cols = []
            for i in range(len(v)):
                h = step[free[i]] if v[i] + step[free[i]] <= self.hi[free[i]] else -step[free[i]]; y = v.copy(); y[i] += h; cols.append((fun(y) - f0) / h)
            return np.stack(cols, 1)
        r = least_squares(fun, self.x[free], bounds=(self.lo[free], self.hi[free]), loss='soft_l1', jac=jac, x_scale=scale[free], max_nfev=iterations)
        self.x[free] = r.x; return float(r.cost)

    def aim_arms(self) -> list[str]:
        """Start each arm along its sleeve where the garment has one (hanging where it has none), and bound the arm bones to ``HANG`` around that: a sleeve's axis is found from its cuff, and the upper and lower arm are turned to it."""
        import sleeves
        from scipy.spatial.transform import Rotation as R
        def arc(a, b):
            a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c = float(a @ b)
            if np.linalg.norm(v) < 1e-9: return np.eye(3)
            K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c)
        names = list(self.figure.rig.names); heads = self.figure.heads; done = []
        for side, sg in (('left', 1), ('right', -1)):
            mask = sleeves.find_sleeve(self.C, self.T, sg); iu, il, ih = (names.index(side + k) for k in ('UpperArm', 'LowerArm', 'Hand'))
            if mask.sum() >= 20: out = sleeves.Sleeve(self.C, self.T, mask, sg).axis                  # from the shoulder toward the cuff
            else: out = np.array([sg * RELAXED[0], -RELAXED[1], 0.0])                           # nothing to pin the arm to: it hangs, and stays near there
            A = arc(heads[il] - heads[iu], out); B = arc(A @ (heads[ih] - heads[il]), out)
            for bone, rot in ((side + 'UpperArm', R.from_matrix(A).as_rotvec()), (side + 'LowerArm', R.from_matrix(A.T @ B @ A).as_rotvec())):
                k = LIMBS.index(bone); lo, hi = POSE + 3 * k, POSE + 3 * k + 3
                self.x[lo:hi] = np.clip(rot, self.lo[lo:hi], self.hi[lo:hi])
                self.lo[lo:hi], self.hi[lo:hi] = np.maximum(self.lo[lo:hi], self.x[lo:hi] - HANG), np.minimum(self.hi[lo:hi], self.x[lo:hi] + HANG)
            if mask.sum() >= 20: done.append(side)
        return done

    def run(self, rounds: int = 3, iterations: int = 30, start: np.ndarray | None = None) -> dict[str, float]:
        """Fit everything; from ``start`` (a solution for the same garment) if given, else from the arms along their sleeves."""
        self.aimed = self.aim_arms()                                         # also bounds the arms of a garment with no sleeves
        if start is not None: self.x = np.clip(start.copy(), self.lo, self.hi); self.aimed = ['warm']
        self.pose0 = self.x[POSE:NV].copy(); everything = np.arange(len(self.x))
        for _ in range(rounds): self.optimise(everything, iterations)
        return self.report()

    def save(self, path: str) -> None:
        np.save(path, self.x)


def search(P, T, base: Settings, genders=(0.0, 1.0), muscles=(0.3, 0.7), rounds=2, iterations=25, log=print, person=None):
    """The fit with the lowest cost over the given genders and muscle settings: (Fit, Settings, results)."""
    results = []; best = None
    for g in genders:
        for m in muscles:
            s = Settings(**{**asdict(base), 'gender': g, 'muscle': m}); f = Fit(P, T, s); r = f.run(rounds, iterations, start=best[1].x if best else None); results.append({'gender': g, 'muscle': m, **r})
            if person:
                import evaluate
                body, _ = f.posed(f.x); sil = evaluate.silhouette_scores(body, f.body.triangles, P * f.x[0] + f.x[1:4], T, person)
                results[-1]['iou'] = float(np.mean([v['iou'] for v in sil.values()])); results[-1]['extra'] = float(np.mean([v['extra'] for v in sil.values()])); results[-1]['missing'] = float(np.mean([v['missing'] for v in sil.values()]))
            log('  gender %.1f muscle %.1f  cost %.0f  poke %.2f fill %.3f cloth %.2f head %.2f floor %.2f' % (g, m, r['cost'], r['poke'], r['fill'], r['cloth'], r['head'], r['floor']))
            if best is None or r['cost'] < best[0]: best = (r['cost'], f, s)
    return best[1], best[2], results


def anchors(P, T, clothes_sheet, person_sheet):
    """(head top, feet) of the person in the scan's units: the rows of the person's silhouette through the camera of the clothes sheet, which has the same framing."""
    import photo
    from PIL import Image
    views, _ = photo.load_views(P, T, clothes_sheet); scale, _, ground = views['front'].camera
    pix = np.asarray(Image.open(person_sheet).convert('RGB'), np.float32); count = photo.view_count(pix); fg = photo.foreground(pix, count)[:, :pix.shape[1] // count]
    rows = np.nonzero((fg > 0).any(1))[0]
    return (ground - rows.min()) / scale, (ground - rows.max()) / scale


if __name__ == '__main__':
    import json
    from lib import load_glb_mesh
    garment, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    C, UV, T, IMG = load_glb_mesh(garment); base = Settings()
    if len(sys.argv) > 4:
        top, feet = anchors(C, T, sys.argv[3], sys.argv[4]); base = Settings(head_top=float(top), feet=float(feet)); print('anchors: head top %.3f feet %.3f (scan units)' % (top, feet), flush=True)
    chosen = json.loads(os.environ.get('FIT_OVERRIDES', '{}'))                    # Settings fields to hold; a gender or muscle given is not searched
    genders = (chosen.pop('gender'),) if 'gender' in chosen else (0.0, 1.0); muscles = (chosen.pop('muscle'),) if 'muscle' in chosen else (0.3, 0.7)
    base = Settings(**{**asdict(base), **chosen}); print('overrides:', chosen, flush=True)
    f, s, results = search(C, T, base, genders=genders, muscles=muscles, log=lambda *a: print(*a, flush=True), person=sys.argv[4] if len(sys.argv) > 4 else None)
    f.save(os.path.join(out, 'fit.npy')); json.dump({'settings': asdict(s), 'results': results, 'report': f.report()}, open(os.path.join(out, 'fit.json'), 'w'), indent=1)
    P, _ = f.posed(f.x); np.savez(os.path.join(out, 'fit_state.npz'), body_P=P, body_T=f.body.triangles, scanned_P=C * f.x[0] + f.x[1:4], scanned_T=T)
    print('chose gender %.1f muscle %.1f  cost %.0f' % (s.gender, s.muscle, f.report()['cost']))
