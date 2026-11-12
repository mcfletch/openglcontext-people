import sys, numpy as np
from PIL import Image
from scipy import ndimage as ndi
import overlay, bake_photo
from build import build as build_figure

def photo_mask(img):
    a = img.astype(np.float32); mask = np.zeros(a.shape[:2], bool)
    for y in range(a.shape[0]):
        bg = np.median(np.r_[a[y, :40], a[y, -40:]], axis=0)
        mask[y] = np.abs(a[y] - bg).sum(1) > 70
    return ndi.binary_opening(ndi.binary_fill_holes(ndi.binary_opening(mask, iterations=2)), iterations=2)

if __name__ == '__main__':
    f, Cn, (macros, details) = build_figure(sys.argv[1])
    photo = np.asarray(Image.open(sys.argv[3]).convert('RGB'))
    mask = photo_mask(photo); ys, xs = np.nonzero(mask)
    print('photo figure rows', ys.min(), ys.max(), 'x range', xs.min(), xs.max())
    top_px, ground_px = ys.min(), ys.max()
    scale, ground = bake_photo.figure_scale(f, top_px, ground_px)
    parts = [p for p in f.parts if p.name != 'low-poly']
    # facing left: the model's front (+z) goes towards -x
    def project(P, cx): return np.stack([cx - scale * P[:, 2], ground - scale * P[:, 1]], 1)
    from PIL import ImageDraw
    cols = {'body': (255, 200, 120), 'hair': (255, 40, 40), 'scanned': (40, 120, 255)}
    def render(cx):
        img = Image.new('RGB', (photo.shape[1], photo.shape[0]), (0, 0, 0)); d = ImageDraw.Draw(img); tris = []
        for p in parts:
            P = p.rest_positions.astype(float); q = project(P, cx)
            for t in p.triangles: tris.append((P[t][:, 0].mean(), cols.get(p.name.split('-')[0], (200, 200, 200)), [tuple(q[i]) for i in t]))
        for _, c, poly in sorted(tris, key=lambda a: a[0]): d.polygon(poly, fill=c)
        return np.asarray(img)
    # align horizontally on the boots: the lower-body silhouette centroids
    r0 = render(600.0); m0 = r0.sum(2) > 0
    low = slice(int(ground_px - 0.2 * (ground_px - top_px)), ground_px)
    cx = 600.0 + (np.nonzero(mask[low])[1].mean() - np.nonzero(m0[low])[1].mean())
    r = render(cx); m = (r.sum(2) > 0)[:, :, None]
    blend = np.where(m, 0.5 * photo + 0.5 * r, photo).astype(np.uint8)
    x0, x1 = int(cx - 200), int(cx + 200)
    Image.fromarray(np.concatenate([photo[:, x0:x1], blend[:, x0:x1]], 1)).save(sys.argv[2])
    iou = ((r.sum(2) > 0) & mask).sum() / ((r.sum(2) > 0) | mask).sum(); print('side silhouette IoU %.3f' % iou, 'cx %.0f scale %.1f' % (cx, scale))
