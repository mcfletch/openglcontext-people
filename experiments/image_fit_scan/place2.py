import sys, numpy as np
from PIL import Image
from place import *
from openglcontext_people.skins import skin_for
from openglcontext_people.wardrobe import tint
x = np.load(sys.argv[1]); m = ScanFit(); m.shape(x)
values = dict(SPEC, weight=float(x[NV]), height=float(x[-1]), **{k: float(v) for k, v in zip(DETAILS, x[NV + 1:-1])})
Cn = unpose(m, x)
uv = np.column_stack([UV[:, 0], 1.0 - UV[:, 1]]).astype(np.float32)
wardrobe.RECIPES['xplaced'] = Placed(positions=Cn, triangles=T, texcoords=uv, image=IMG)
f = make(dict(values, over='xplaced', hair='plait_red'))
macros = Macros(gender=0.0, african=0.0, asian=0.0, caucasian=1.0, age=0.5, weight=x[NV], muscle=0.4, height=0.5, proportions=0.5)
photo = np.array(Image.open('front.png').convert('RGB')); seg = np.array(Image.open('s_front_1.png').convert('RGB'))
cy = (seg[:, :, 0] < 90) & (seg[:, :, 1] > 200) & (seg[:, :, 2] > 200)
colour = tuple(np.median(photo[cy], axis=0) / 255.0); print('skin', np.round(colour, 3), cy.sum())
skin = tint(skin_for(f, {**dict(zip(MACROS, [0.5, x[NV], 0.4, x[-1], 0.5])), 'gender': 0.0, 'african': 0.0, 'asian': 0.0, 'caucasian': 1.0}), colour)
open(sys.argv[2] + '.glb', 'wb').write(export_glb(f, skin, clips=['Idle_Loop', 'Walk_Loop']))
