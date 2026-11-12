import numpy as np, sys
from PIL import Image
import bake_photo as B, lib
from build import build as build_figure
from scipy import ndimage as ndi
f, Cn, _ = build_figure('aligned5.npy', verbose=False)
scale, ground = B.figure_scale(f)
parts = [p for p in f.parts if p.name != 'low-poly']; part = next(p for p in parts if p.name == 'scanned')
lab = B.labels(); project, depth, sgn = B.camera('back', scale, B.ground if False else ground)
Z = B.zbuffer(parts, project, depth)
# per cloth *vertex*: projected, depth test, label test, facing
P = part.rest_positions.astype(float); q = project(P); px = np.clip(np.round(q[:, 0]).astype(int), 0, B.W - 1); py = np.clip(np.round(q[:, 1]).astype(int), 0, B.H - 1)
zt = depth(P); vis = zt >= Z[py, px] - B.TOLERANCE
okl = ndi.binary_erosion(lab == 3, iterations=3)[py, px]
img = np.zeros((B.H, B.W, 3), np.uint8)
for (mask, col) in ((~vis, (255, 0, 0)), (vis & ~okl, (0, 0, 255)), (vis & okl, (0, 255, 0))):
    img[py[mask], px[mask]] = col
img = ndi.maximum_filter(img, size=(3, 3, 1))
back = np.asarray(Image.open('easy.png').convert('RGB'))
Image.fromarray(np.concatenate([back[:, 608:], img[:, 608:]], 1)).save('diag_back.png')
print('vertices: not visible %.2f, visible but label-rejected %.2f, accepted %.2f' % ((~vis).mean(), (vis & ~okl).mean(), (vis & okl).mean()))
