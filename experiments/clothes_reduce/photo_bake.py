"""Project the clothes-only FLUX sheet onto the reduced mesh and blend it over the texture baked from the scan."""
import sys, os, types, numpy as np
sys.path.insert(0, '/workspaces/OpenGL-dev/opengl_people/experiments/image_fit_scan')
from PIL import Image
from scipy import ndimage as ndi
import views as V, bake_photo as B
W, H = V.W, V.H
D = '/tmp/claude-1000/-workspaces-OpenGL-dev/45035786-111e-4c31-addb-4a120c614166/scratchpad/dec/'
base = sys.argv[1]; out = sys.argv[2]; T = 1024
sheet = np.asarray(Image.open('/tmp/claude-1000/-workspaces-OpenGL-dev/45035786-111e-4c31-addb-4a120c614166/scratchpad/exp2/base_input.png').convert('RGB'), np.float32)
d = np.load(base + '_mesh.npz'); Q, F, uv_g = d['Q'], d['F'], d['uv']
uv = np.column_stack([uv_g[:, 0], 1 - uv_g[:, 1]])                      # the library's v runs up
part = types.SimpleNamespace(name='scanned', rest_positions=Q, triangles=F, mesh=types.SimpleNamespace(texcoords=uv))
fig = types.SimpleNamespace(parts=[part])
# foreground: what differs from the backdrop row by row
fg = np.zeros((H, W), np.uint8)
for lo, hi in ((0, 608), (608, W)):
    h = sheet[:, lo:hi]; edge = np.concatenate([h[:, :40], h[:, -40:]], 1); bg = np.median(edge, axis=1)[:, None, :]
    diff = np.linalg.norm(h - bg, axis=2); m = ndi.binary_opening(diff > 22, iterations=2)
    m = ndi.binary_fill_holes(m); lab, n = ndi.label(m); sizes = ndi.sum(m, lab, range(1, n + 1)); keep = np.isin(lab, 1 + np.nonzero(sizes > 2000)[0])
    fg[:, lo:hi] = np.where(keep, 3, 0)
Image.fromarray((fg > 0).astype(np.uint8) * 255).save(D + 'fg.png')
ys, xs = np.nonzero(fg[:, :608] > 0); ys2, xs2 = np.nonzero(fg[:, 608:] > 0)
top, floor = Q[:, 1].max(), Q[:, 1].min()
scale = (ys.max() - ys.min()) / (top - floor); ground = ys.max() + floor * scale
views = {'front': V.View('front', sheet, fg, slice(0, 608), scale, 0.5 * (xs.min() + xs.max()), ground),
         'back': V.View('back', sheet, fg, slice(608, W), scale, 608 + 0.5 * (xs2.min() + xs2.max()), ground)}
for v in views.values(): v.refine([part])
os.environ.setdefault('X', '')
acc, wsum, tri_map, (vacc, vw, bp) = B.bake_part(fig, 'scanned', views, T=T, allowed=(3,), min_facing=0.1, erosion=2)
seen = wsum > 0
photo = np.where(seen[..., None], acc / np.maximum(wsum, 1e-9)[..., None], 0)
w = ndi.gaussian_filter(np.clip(wsum / 0.35, 0, 1), 1.0) * seen
bake0 = np.asarray(Image.open(base + '.png').convert('RGB'), np.float32)
result = w[..., None] * photo + (1 - w[..., None]) * bake0
Image.fromarray(np.clip(result, 0, 255).astype(np.uint8)).save(out + '.png')
print('photo covers %.0f%% of the used texels' % (100 * w[tri_map >= 0].mean()))
