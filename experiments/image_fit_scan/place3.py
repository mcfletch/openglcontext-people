import sys, numpy as np
from PIL import Image
from place import *
from scipy import ndimage as ndi
from openglcontext_people.skins import skin_for
from openglcontext_people.wardrobe import tint
x = np.load(sys.argv[1]); m = ScanFit(); m.shape(x)
values = dict(SPEC, weight=float(x[NV]), height=float(x[-1]), **{k: float(v) for k, v in zip(DETAILS, x[NV + 1:-1])})
Cn = unpose(m, x)
f0 = make(dict(values, hair='none'))                      # the body at the fitted shape, for its joints
Cn, arm_shares = snap_sleeves(list(f0.rig.names), f0.heads, Cn)
body0 = next(p for p in f0.parts if p.name == 'body')
bp, bn = body0.rest_positions.astype(float), body0.rest_normals.astype(float)
def inside_fraction(P):
    cen = P[T].mean(1)
    out = []
    for Q in (P, cen):
        dist, idx = cKDTree(bp).query(Q); out.append((((Q - bp[idx]) * bn[idx]).sum(1) < 0.004).mean())
    return out
print('inside before: vertices %.3f triangles %.3f' % tuple(inside_fraction(Cn)))
for k in range(4):
    Cn, need = push_out(Cn, T, bp, bn, clearance=0.010, reach=0.10)
    print('pass', k, 'pushed %d, max %.3f; inside: vertices %.3f triangles %.3f' % ((need > 0).sum(), need.max(), *inside_fraction(Cn)))
holds = scan_holds(list(f0.rig.names), f0.heads, Cn, arm_shares)
for name, (s, p) in zip(['own', 'armL', 'armR', 'legL', 'legR', 'skirtL', 'skirtR'], holds): print('%-7s mean share %.3f' % (name, s.mean()))
uv = np.column_stack([UV[:, 0], 1.0 - UV[:, 1]]).astype(np.float32)
wardrobe.RECIPES['xplaced'] = PlacedByPart(positions=Cn, triangles=T, texcoords=uv, image=IMG, holds=holds, shape=f0.positions.copy())
f = make(dict(values, over='xplaced', hair='plait_red'))
photo = np.array(Image.open('front.png').convert('RGB')); seg = np.array(Image.open('s_front_1.png').convert('RGB'))
cy = (seg[:, :, 0] < 90) & (seg[:, :, 1] > 200) & (seg[:, :, 2] > 200)
colour = tuple(np.median(photo[cy], axis=0) / 255.0)
skin = tint(skin_for(f, {**dict(zip(MACROS, [0.5, x[NV], 0.4, x[-1], 0.5])), 'gender': 0.0, 'african': 0.0, 'asian': 0.0, 'caucasian': 1.0}), colour)
# where the shell is near the body (and has holes), the body shows the shell's colour, not skin
body = next(p for p in f.parts if p.name == 'body')
bpos = body.rest_positions.astype(float)
dist, idx = cKDTree(Cn).query(bpos)
blur = ndi.uniform_filter(np.asarray(IMG, np.float32), size=(9, 9, 1))
px = np.clip((UV[:, 0] * IMG.width).astype(int), 0, IMG.width - 1); py = np.clip((UV[:, 1] * IMG.height).astype(int), 0, IMG.height - 1)
vcol = blur[py, px]
weight = np.clip((0.05 - dist) / 0.02, 0.0, 1.0)
skin = cover_skin(skin, body, weight, vcol[idx])
print('body vertices covered: %.0f%%' % (100 * (weight > 0.5).mean()))
open(sys.argv[2] + '.glb', 'wb').write(export_glb(f, skin, clips=['Idle_Loop', 'Walk_Loop']))
print('wrote', sys.argv[2])
