"""Orthographic render of a figure's rest pose over the photo, aligned at the soles and the top of the hair."""
import sys, numpy as np
from PIL import Image, ImageDraw

COL = {'body': (255, 200, 120), 'hair': (255, 40, 40), 'scanned': (40, 120, 255), 'low-poly': (255, 255, 255)}

def render(parts, yaw_back, scale, cx, ground, size):
    img = Image.new('RGB', size, (0, 0, 0)); d = ImageDraw.Draw(img); tris = []
    for p in parts:
        P = p.rest_positions.astype(float); sgn = -1.0 if yaw_back else 1.0
        x = cx + scale * sgn * P[:, 0]; y = ground - scale * P[:, 1]; z = sgn * P[:, 2]
        col = COL.get(p.name, (200, 200, 200))
        for t in p.triangles: tris.append((z[t].mean(), col, [(x[i], y[i]) for i in t]))
    for _, c, poly in sorted(tris, key=lambda a: a[0]): d.polygon(poly, fill=c)
    return np.asarray(img)

def overlay(f, photo, out, top_px=22, ground_px=812, front_cx=304, back_cx=912):
    hair = [p for p in f.parts if p.name.startswith('hair')]
    top = max(p.rest_positions[:, 1].max() for p in f.parts if p.name in ('body',) or p.name.startswith('hair'))
    floor = min(p.rest_positions[:, 1].min() for p in f.parts)
    scale = (ground_px - top_px) / (top - floor); ground = ground_px + scale * floor * 0 + (floor * scale)
    ground = ground_px + floor * scale          # y pixel of height 0
    W = photo.shape[1]
    tiles = []
    for back, cx in ((False, front_cx), (True, back_cx)):
        r = render(f.parts, back, scale, cx, ground, (W, photo.shape[0]))
        m = (r.sum(2) > 0)[:, :, None]
        blend = np.where(m, 0.5 * photo + 0.5 * r, photo).astype(np.uint8)
        x0, x1 = (0, W // 2) if not back else (W // 2, W)
        tiles.append(np.concatenate([photo[:, x0:x1], blend[:, x0:x1]], 1))
    Image.fromarray(np.concatenate(tiles, 1)).save(out); print('scale px/m %.1f' % scale)

if __name__ == '__main__':
    from place3 import f   # builds the figure
    overlay(f, np.asarray(Image.open('easy.png').convert('RGB')), sys.argv[1])
