"""Project the clothes-only FLUX sheet onto the reduced mesh and blend it over the texture baked from the scan."""
import argparse, os, sys, types, numpy as np
sys.path.insert(0, '/workspaces/OpenGL-dev/openglcontext-people/experiments/image_fit_scan')
from PIL import Image
from scipy import ndimage as ndi
import views as V, bake_photo as B
ap = argparse.ArgumentParser(); ap.add_argument('base'); ap.add_argument('out'); ap.add_argument('--sheet', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'inputs', 'clothes-only-sheet.png'))
args = ap.parse_args(); base, out, T = args.base, args.out, 1024
d = np.load(base + '_mesh.npz'); Q, F, uv_g = d['Q'], d['F'], d['uv']
uv = np.column_stack([uv_g[:, 0], 1 - uv_g[:, 1]])                      # the library's v runs up
part = types.SimpleNamespace(name='scanned', rest_positions=Q, triangles=F, mesh=types.SimpleNamespace(texcoords=uv))
fig = types.SimpleNamespace(parts=[part])
import photo as sheets
views, sheet = sheets.load_views(Q, F, args.sheet); B.W, B.H = V.W, V.H
acc, wsum, tri_map, (vacc, vw, bp) = B.bake_part(fig, 'scanned', views, T=T, allowed=(3,), min_facing=0.1, erosion=2)
seen = wsum > 0
photo = np.where(seen[..., None], acc / np.maximum(wsum, 1e-9)[..., None], 0)
w = ndi.gaussian_filter(np.clip(wsum / 0.35, 0, 1), 1.0) * seen
bake0 = np.asarray(Image.open(base + '.png').convert('RGB'), np.float32)
result = w[..., None] * photo + (1 - w[..., None]) * bake0
Image.fromarray(np.clip(result, 0, 255).astype(np.uint8)).save(out + '.png')
print('photo covers %.0f%% of the used texels' % (100 * w[tri_map >= 0].mean()))
