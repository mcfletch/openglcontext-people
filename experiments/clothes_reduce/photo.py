"""A clothes-only sheet (one or two views, any size) as orthographic views registered to a mesh's silhouette."""
import sys, types, numpy as np
sys.path.insert(0, '/workspaces/OpenGL-dev/openglcontext-people/experiments/image_fit_scan')
from PIL import Image
from scipy import ndimage as ndi
import views as V


def view_count(pix):
    """Two views side by side when the sheet is much wider than tall, else one."""
    return 2 if pix.shape[1] >= 1.4 * pix.shape[0] else 1


def backdrop(view, rounds=4, keep=16.0, degree=3):
    """The backdrop of one view (float RGB, H by W by 3) as a smooth surface of x and y per channel, fitted to the pixels that match it.

    Studio backdrops fall off toward the edges, and a pale garment can sit within a few grey levels of the middle of the backdrop while the edges are far darker, so
    the colour of a row's edges does not stand for the whole row.  The fit starts from each row's edge colour and is repeated on the pixels within ``keep`` of the last fit.
    """
    H, W = view.shape[:2]; yy, xx = np.mgrid[0:H, 0:W]; u, v = xx / W * 2 - 1, yy / H * 2 - 1
    basis = np.stack([u ** i * v ** j for i in range(degree + 1) for j in range(degree + 1 - i)], -1)
    side = np.concatenate([view[:, :40], view[:, -40:]], 1); fit = np.median(side, axis=1)[:, None, :] * np.ones((1, W, 1))
    sample = np.random.default_rng(0).random((H, W)) < 0.15
    for _ in range(rounds):
        trusted = ndi.binary_erosion(np.linalg.norm(view - fit, axis=2) < keep, iterations=4) & sample
        design = basis[trusted]; fit = np.stack([basis @ np.linalg.lstsq(design, view[..., c][trusted], rcond=None)[0] for c in range(3)], -1)
    return fit


def foreground(pix, count=None, strong=40, weak=14, smallest=2000):
    """A uint8 map, 3 where the garment is, per view of the sheet (``count`` views side by side).

    A pixel differs from the backdrop (``backdrop``) by more than ``weak`` and is joined, through such pixels, to one that differs by more than ``strong``.  A floor or
    wall shadow, or a patch of light on the wall, is the backdrop scaled by the same factor in every channel, to between 0.55 and 1.15 of it, and is not counted; black cloth is darker still.
    Gaps of up to eight pixels are closed, interior holes filled, and pieces smaller than ``smallest`` pixels dropped."""
    count = count or view_count(pix); H, W = pix.shape[:2]; fg = np.zeros((H, W), np.uint8); edges = W // count
    for k in range(count):
        lo, hi = k * edges, (k + 1) * edges if k < count - 1 else W; h = pix[:, lo:hi]; bg = backdrop(h); diff = np.linalg.norm(h - bg, axis=2)
        ratio = h / np.maximum(bg, 1.0); shadow = (ratio.max(2) - ratio.min(2) < 0.04) & (ratio.mean(2) > 0.55) & (ratio.mean(2) < 1.15)
        core = ndi.binary_opening((diff > strong) & ~shadow, iterations=2); weak_lab, n_weak = ndi.label((diff > weak) & ~shadow)
        m = np.isin(weak_lab, np.unique(weak_lab[core & (weak_lab > 0)]))
        m = ndi.binary_fill_holes(ndi.binary_closing(ndi.binary_opening(m, iterations=2), iterations=8)); lab, n = ndi.label(m); sizes = ndi.sum(m, lab, range(1, n + 1))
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
