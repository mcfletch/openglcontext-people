"""Fit MakeHuman's face sliders so the face's landmarks match a portrait's: each of the 468 landmarks found on a render of the
head is attached to the mesh, moves with it as the sliders change, and is compared with the portrait's after a similarity alignment."""
import json, sys, numpy as np
import char
from PIL import Image
from scipy.optimize import least_squares
from build import *
import headrender, facebake, face_pipeline

FACE = ['head-scale-horiz-decr-incr', 'head-scale-vert-decr-incr', 'head-fat-decr-incr', 'forehead-scale-vert-decr-incr', 'cheek-bones-decr-incr',
        'chin-prominent-decr-incr', 'chin-width-decr-incr', 'eye-scale-decr-incr', 'eye-height1-decr-incr', 'nose-scale-vert-decr-incr',
        'nose-width1-decr-incr', 'nose-volume-decr-incr', 'mouth-scale-horiz-decr-incr', 'mouth-upperlip-volume-decr-incr',
        'mouth-lowerlip-volume-decr-incr', 'ear-scale-decr-incr']

# which landmarks to trust: the oval, eyes, brows, nose and mouth; not the irises or the forehead top, which the hair covers
WEIGHT_GROUPS = {'oval': facebake.OVAL}

#: The engine's captures measure the face this much smaller than the renders the fit measures; the fit aims that much larger.
CAPTURE_GAIN = (1.064, 1.086)

def sliders(theta):
    """Slider values for the free parameters; ``head-aspect`` trades head width for head height at constant size."""
    return dict(zip(FACE, [float(v) for v in theta]))

def similarity(src, dst, w=None):
    """The scale, rotation and shift that carry ``src`` onto ``dst`` (weighted least squares); the carried points."""
    w = np.ones(len(src)) if w is None else w; w = w / w.sum()
    ms, md = (w[:, None] * src).sum(0), (w[:, None] * dst).sum(0); a, b = src - ms, dst - md
    H = (w[:, None] * a).T @ b; U, S, Vt = np.linalg.svd(H); R = (U @ Vt).T
    if np.linalg.det(R) < 0: Vt[-1] *= -1; R = (U @ Vt).T
    s = S.sum() / (w[:, None] * a * a).sum()
    return (s * (R @ a.T)).T + md

def measure_at_photo_resolution(f0, skin, px_per_m, centre_px=(305.0, 70.0)):
    """Face width and height (cheek landmarks, forehead to chin) of the model measured as the photo's are: its head rendered at the
    photo's own scale, enlarged 3x like the photo crop, then read by the same landmark detector. Returns (width, height) in photo pixels."""
    top = max(p.rest_positions[:, 1].max() for p in f0.parts if p.name == 'body')
    centre = np.array([0.0, top - 0.10])
    bx0, by0, bx1, by1 = char.get('photo_head_crop')
    img, info = headrender.render_head(f0, {'body': skin}, scale=px_per_m, size=(bx1 - bx0, by1 - by0), centre=centre)
    up = img.resize((630, 660), Image.BICUBIC); up.save('lowres_head.png')
    lm = face_pipeline.landmarks('lowres_head.png')['lowres_head.png']
    return abs(lm[454][0] - lm[234][0]) / 3, abs(lm[152][1] - lm[10][1]) / 3

def attach(body, info, lm_model):
    """Per landmark on the body in the head render: the three vertices under it and their barycentric weights."""
    W, H = info['size']; keep, verts, bary = [], [], []
    for i in range(468):
        x, y = int(round(lm_model[i][0])), int(round(lm_model[i][1]))
        if not (0 <= x < W and 0 <= y < H): continue
        if info['part'][y, x] != info['body_index']: continue
        k = info['tri'][y, x]
        if k < 0: continue
        keep.append(i); verts.append(body.triangles[k]); bary.append(info['bary'][y, x])
    return np.array(keep), np.array(verts), np.array(bary)

def fit_face(xpath='aligned5.npy', portrait_path=None, verbose=True):
    portrait_path = portrait_path or char.get('portrait')
    x = np.load(xpath); macros, details = shape_of(x)
    f0 = make(dict(SPEC, hair='none', eyes=EYES)); f0.reshape(macros, details)
    body = next(p for p in f0.parts if p.name == 'body')
    skin = skin_of(f0, macros, face_pipeline.portrait_colour(portrait_path))
    img, info = headrender.render_head(f0, {'body': skin}); info['body_index'] = [i for i, p in enumerate(f0.parts) if p.name == 'body'][0]
    img.save('facefit_head.png')
    lms = face_pipeline.landmarks(portrait_path, 'facefit_head.png'); lm_p, lm_m = lms[portrait_path], lms['facefit_head.png']
    keep, verts, bary = attach(body, info, lm_m)
    target = np.array([lm_p[i][:2] for i in keep], float); print('landmarks attached to the mesh: %d of 468' % len(keep))
    top = {i: 1.0 for i in keep}; w = np.array([2.0 if i in facebake.OVAL else 1.0 for i in keep])
    def project(theta):
        d = dict(details); d.update(sliders(theta)); f0.reshape(macros, d)
        P = body.rest_positions.astype(float); L = (P[verts] * bary[:, :, None]).sum(1)
        return np.c_[L[:, 0], -L[:, 1]]                      # front view: x right, y down
    def residual(theta):
        q = project(theta); aligned = similarity(q, target, w)
        scale = np.ptp(target[:, 0])
        return ((aligned - target) / scale * w[:, None] * 40).ravel()
    # absolute size: the full-body photo's own face landmarks (a 3x crop of the photo at (200, 0)), in photo pixels
    ph = json.load(open(char.get('photo_head_landmarks')))['photo_head.png']
    bx0, by0, bx1, by1 = char.get('photo_head_crop'); kk = 630.0 / (bx1 - bx0)
    target_px = np.array([[bx0 + ph[i][0] / kk, by0 + ph[i][1] / kk] for i in keep], float)
    import views as _V
    px_per_m = _V.setup_views(f0, names=('front',), refine=False, verbose=False)['front'].scale * 0.985
    face_w = np.ptp(target_px[:, 0])
    def residual_abs(theta):
        q = project(theta) * px_per_m; shift = (target_px - q).mean(0)
        return ((q + shift - target_px) / face_w * w[:, None] * 40 * 1.2).ravel()
    base_residual = residual
    def residual(theta):
        return np.r_[base_residual(theta), residual_abs(theta), theta * 0.5]
    nF = len(FACE)
    theta0 = np.zeros(len(FACE)); r0 = residual(theta0)
    def jac(theta, h=0.06):
        f0_ = residual(theta); cols = []
        for i in range(len(theta)):
            s = theta.copy(); step = h if theta[i] + h <= char.get('face_bound') else -h; s[i] += step; cols.append((residual(s) - f0_) / step)
        return np.stack(cols, 1)
    res = least_squares(residual, theta0, jac=jac, bounds=(-char.get('face_bound'), char.get('face_bound')), x_scale=0.3, loss='soft_l1', max_nfev=40)
    r1 = residual(res.x)
    err = lambda r: np.sqrt((r[:-len(FACE)] ** 2).mean()) / 40
    print('landmark error (share of face width): before %.4f after %.4f' % (err(r0), err(r1)))
    for k, v in sliders(res.x).items(): print('  %-36s %+.2f' % (k, v))
    # absolute size, solved directly: the head width and height sliders until the face measures what the photo's does
    pos = {int(i): k for k, i in enumerate(keep)}
    meas = lambda q, a, b, axis: abs(q[pos[a], axis] - q[pos[b], axis])
    want_w = meas(target_px, 234, 454, 0) * char.get('capture_gain')[0]; want_h = meas(target_px, 10, 152, 1) * char.get('capture_gain')[1]
    theta = res.x.copy(); ih, iv = FACE.index('head-scale-horiz-decr-incr'), FACE.index('head-scale-vert-decr-incr')
    for it in range(8):
        q = project(theta) * px_per_m; got_w, got_h = meas(q, 234, 454, 0), meas(q, 10, 152, 1)
        if verbose: print('  size pass %d: face width %.1f (want %.1f) height %.1f (want %.1f)' % (it, got_w, want_w, got_h, want_h))
        theta[ih] = np.clip(theta[ih] + 1.3 * (want_w / got_w - 1) / 0.19, -char.get('face_bound'), char.get('face_bound'))
        theta[iv] = np.clip(theta[iv] + 1.3 * (want_h / got_h - 1) / 0.115, -char.get('face_bound'), char.get('face_bound'))
    q = project(theta) * px_per_m; print('  final: face width %.1f (want %.1f) height %.1f (want %.1f)' % (meas(q, 234, 454, 0), want_w, meas(q, 10, 152, 1), want_h))
    # the detector sees the model differently at different sizes: close the remaining gap measuring as the photo is measured
    for it in range(char.get('lowres_passes')):
        f0.reshape(macros, {**details, **sliders(theta)})
        got_w, got_h = measure_at_photo_resolution(f0, skin, px_per_m)
        print('  photo-resolution pass %d: face width %.1f (want %.1f) height %.1f (want %.1f)' % (it, got_w, want_w, got_h, want_h))
        theta[ih] = np.clip(theta[ih] + 1.1 * (want_w / got_w - 1) / 0.19, -char.get('face_bound'), char.get('face_bound'))
        theta[iv] = np.clip(theta[iv] + 1.1 * (want_h / got_h - 1) / 0.115, -char.get('face_bound'), char.get('face_bound'))
    f0.reshape(macros, details)
    return sliders(theta)

if __name__ == '__main__':
    out = fit_face()
    json.dump(out, open('face_sliders.json', 'w'), indent=1)
