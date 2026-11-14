"""Close-up diagnostic renders of a dressed figure's body (skin colour) and garment (grey), from a .npz written by dress.py --state."""
import argparse, os, numpy as np
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl'); os.environ.setdefault('EGL_PLATFORM', 'surfaceless'); os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE', '1')
import glview
from PIL import Image

REGIONS = {'front': ((0, 1.2, 0), 1.5, (0, 0, 1)), 'back': ((0, 1.2, 0), 1.5, (0, 0, -1)), 'right': ((-0.35, 1.25, 0), 0.8, (-1, 0, 0.4)), 'left': ((0.35, 1.25, 0), 0.8, (1, 0, 0.4)),
           'chest': ((0, 1.3, 0.1), 0.6, (0.3, 0, 1)), 'neck': ((0, 1.5, 0.05), 0.4, (0.5, 0.2, 1)), 'hem': ((0, 0.75, 0), 0.9, (0.5, 0.2, 1)), 'legs': ((0, 0.4, 0), 0.9, (0.5, 0.1, 1)),
           'cuff_l': ((0.45, 1.22, 0.05), 0.3, (0.6, 0.5, 1)), 'cuff_l2': ((0.45, 1.22, 0.05), 0.3, (1, 0.2, -0.3)), 'shoulder_r': ((-0.28, 1.4, 0.0), 0.4, (-1, 0.5, 0.6)), 'sleeve_l': ((0.42, 1.25, 0.05), 0.55, (0.2, 0.4, 1)), 'sleeve_l_back': ((0.42, 1.25, 0.05), 0.55, (0.3, 0.3, -1)), 'neck2': ((0, 1.45, 0), 0.35, (0, 0.8, 1))}

def render(state, region, size=700, view=glview.Viewer):
    (centre, extent, direction) = REGIONS[region]
    bp, bt, cp, ct = state['body_P'], state['body_T'], state['scanned_P'], state['scanned_T']
    P = np.concatenate([bp, cp]); T = np.concatenate([bt, ct + len(bp)])
    v = view(size); v.upload(P, T); depth, n, ident = v.render(direction, centre, extent)
    light = np.array([0.4, 0.6, 0.7]); light /= np.linalg.norm(light); shade = 0.25 + 0.75 * np.clip(np.abs(n @ light), 0, 1)
    body = (ident >= 0) & (ident < len(bt)); cloth = ident >= len(bt)
    img = np.full((size, size, 3), 0.18); img[body] = shade[body, None] * np.array([0.95, 0.7, 0.6]); img[cloth] = shade[cloth, None] * np.array([0.7, 0.72, 0.8])
    return (img * 255).astype(np.uint8)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('states', nargs='+'); ap.add_argument('--regions', default='front,back,right,left')
    a = ap.parse_args(); rows = []
    for r in a.regions.split(','): rows.append(np.hstack([render(np.load(s), r) for s in a.states]))
    Image.fromarray(np.vstack(rows)).save(a.out)
