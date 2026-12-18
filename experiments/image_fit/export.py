import sys, numpy as np
from fit2 import *
from openglcontext_people.export import export_glb
from openglcontext_people.skins import skin_for
m = Multi(); m.load(sys.argv[1] + '.npz'); m.apply_shape(m.shape)
vals = dict(gender=1.0, **dict(zip(MACROS, m.shape[:5])))
skin = skin_for(m.f, {**vals, 'african': 0.0, 'asian': 0.0, 'caucasian': 1.0})
# skin colour from the image: the median of the skin-class pixels (cheeks and hands) of the front view
import numpy as _np
from PIL import Image as _I
from openglcontext_people.wardrobe import tint
pix = _np.array(_I.open('../keeper.png').convert('RGB'))[:, :608][_np.load('labels.npy')[:, :608] == 1]
pix = pix[(pix.max(1) > 90)]
colour = tuple(_np.median(pix, axis=0) / 255.0); print('skin colour', _np.round(colour, 3))
skin = tint(skin, colour)
data = export_glb(m.f, skin, clips=['Idle_Loop'] if len(sys.argv) < 4 else None)
open(sys.argv[2], 'wb').write(data); print('wrote', sys.argv[2], len(data) // 1024, 'KiB')
tri = sum(len(p.triangles) for p in m.f.parts); print('triangles', tri, [(p.name, len(p.triangles)) for p in m.f.parts])
