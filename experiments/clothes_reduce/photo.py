"""A clothes-only sheet (one or two views, any size) as orthographic views registered to a mesh's silhouette."""
import sys, types, numpy as np
sys.path.insert(0, '/workspaces/OpenGL-dev/opengl_people/experiments/image_fit_scan')
from PIL import Image
from scipy import ndimage as ndi
import views as V


def view_count(pix):
    """Two views side by side when the sheet is much wider than tall, else one."""
    return 2 if pix.shape[1] >= 1.4 * pix.shape[0] else 1


def foreground(pix, count=None, strong=55, weak=22, grow=6, smallest=2000):
    """A uint8 map, 3 where the garment is, per view of the sheet (``count`` views side by side).

    A pixel differs from the backdrop of its row by more than ``weak`` and lies within ``grow`` pixels of one that differs by more than ``strong``: a floor shadow
    is the backdrop a little darker, so it is a weak difference and nowhere near a strong one.  Pieces smaller than ``smallest`` pixels are dropped."""
    count = count or view_count(pix); H, W = pix.shape[:2]; fg = np.zeros((H, W), np.uint8); edges = W // count
    for k in range(count):
        lo, hi = k * edges, (k + 1) * edges if k < count - 1 else W; h = pix[:, lo:hi]; side = np.concatenate([h[:, :40], h[:, -40:]], 1); bg = np.median(side, axis=1)[:, None, :]
        diff = np.linalg.norm(h - bg, axis=2); core = ndi.binary_opening(diff > strong, iterations=2); m = (diff > weak) & ndi.binary_dilation(core, iterations=grow)
        m = ndi.binary_fill_holes(ndi.binary_opening(m, iterations=2)); lab, n = ndi.label(m); sizes = ndi.sum(m, lab, range(1, n + 1))
        fg[:, lo:hi] = np.where(np.isin(lab, 1 + np.nonzero(sizes > smallest)[0]), 3, 0)
    return fg


def load_views(P, F, sheet):
    """The sheet's views (front, and back for a sheet of two), their cameras fitted to the silhouette of the mesh (P, F); returns (views, sheet pixels)."""
    pix = np.asarray(Image.open(sheet).convert('RGB'), np.float32); H, W = pix.shape[:2]; V.W, V.H = W, H; count = view_count(pix); edge = W // count
    part = types.SimpleNamespace(name='scanned', rest_positions=P, triangles=F); fg = foreground(pix, count)
    regions = [(0, edge if count > 1 else W), (edge, W)][:count]; names = ['front', 'back'][:count]
    spans = [np.nonzero(fg[:, lo:hi] > 0) for lo, hi in regions]
    ys, xs = spans[0]; top, floor = P[:, 1].max(), P[:, 1].min(); scale = (ys.max() - ys.min()) / (top - floor); ground = ys.max() + floor * scale
    views = {}
    for name, (lo, hi), (sy, sx) in zip(names, regions, spans):
        views[name] = V.View(name, pix, fg, slice(lo, hi), scale, lo + 0.5 * (sx.min() + sx.max()), ground)
    for v in views.values(): v.refine([part], verbose=False)
    return views, pix
