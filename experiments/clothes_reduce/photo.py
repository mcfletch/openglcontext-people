"""The clothes-only FLUX sheet as two orthographic views (front, back) registered to a mesh's silhouette."""
import sys, types, numpy as np
sys.path.insert(0, '/workspaces/OpenGL-dev/opengl_people/experiments/image_fit_scan')
from PIL import Image
from scipy import ndimage as ndi
import views as V

def load_views(P, F, sheet):
    """The sheet's front and back views, their cameras fitted to the silhouette of the mesh (P, F); returns (views, sheet pixels)."""
    pix = np.asarray(Image.open(sheet).convert('RGB'), np.float32); W, H = V.W, V.H
    part = types.SimpleNamespace(name='scanned', rest_positions=P, triangles=F)
    fg = np.zeros((H, W), np.uint8)
    for lo, hi in ((0, 608), (608, W)):
        h = pix[:, lo:hi]; edge = np.concatenate([h[:, :40], h[:, -40:]], 1); bg = np.median(edge, axis=1)[:, None, :]
        m = ndi.binary_opening(np.linalg.norm(h - bg, axis=2) > 22, iterations=2); m = ndi.binary_fill_holes(m)
        lab, n = ndi.label(m); sizes = ndi.sum(m, lab, range(1, n + 1)); fg[:, lo:hi] = np.where(np.isin(lab, 1 + np.nonzero(sizes > 2000)[0]), 3, 0)
    ys, xs = np.nonzero(fg[:, :608] > 0); ys2, xs2 = np.nonzero(fg[:, 608:] > 0)
    top, floor = P[:, 1].max(), P[:, 1].min(); scale = (ys.max() - ys.min()) / (top - floor); ground = ys.max() + floor * scale
    views = {'front': V.View('front', pix, fg, slice(0, 608), scale, 0.5 * (xs.min() + xs.max()), ground),
             'back': V.View('back', pix, fg, slice(608, W), scale, 608 + 0.5 * (xs2.min() + xs2.max()), ground)}
    for v in views.values(): v.refine([part], verbose=False)
    return views, pix
