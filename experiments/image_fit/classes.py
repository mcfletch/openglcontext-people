import sys, numpy as np
from PIL import Image, ImageDraw
from fit import *
from lib import CLS
COL = np.array([[255,255,255],[0,255,255],[255,0,0],[0,200,0],[0,100,255],[255,255,0],[255,0,180]], np.uint8)
def render_classes(parts, cam, view):
    img = Image.new('P', (W, H), 0); d = ImageDraw.Draw(img)
    tris = []
    for part, Q in parts:
        q = cam.project(Q); c = CLS[part.name]
        z = Q[:, 2] * (-1 if cam.back else 1)             # toward the camera is larger
        for t in part.triangles:
            tris.append((z[t].mean() + (0.02 if part.name != 'body' else 0), c, [tuple(q[i]) for i in t]))
    for z, c, poly in sorted(tris, key=lambda a: a[0]): d.polygon(poly, fill=c)
    return np.array(img)
def score(parts, cams):
    out = {}; maps = {}
    for view in ('front', 'back'):
        r = render_classes(parts, cams[view], view)
        sl = slice(0, MID) if view == 'front' else slice(MID, W)
        t = np.zeros_like(lab); t[:, sl] = lab[:, sl]
        rr = np.zeros_like(r); rr[:, sl] = r[:, sl]
        if view == 'back':                      # the sheet's back view cannot tell vest from apron
            t[t == 4] = 3; rr[rr == 4] = 3
        res = {}
        for c in range(7):
            a = rr == c; b = t == c
            res[c] = (a & b).sum() / max((a | b).sum(), 1)
        out[view] = res; maps[view] = (rr, t)
    return out, maps
if __name__ == '__main__':
    fit = Fit(); x = np.load(sys.argv[1] + '.npy')
    parts, P, cams = fit.model(x)
    out, maps = score(parts, cams)
    names = ['bg', 'skin', 'shirt', 'vest', 'apron', 'trousers', 'shoes']
    for v in out: print(v, ' '.join('%s %.2f' % (names[c], s) for c, s in out[v].items()))
    rr = np.maximum(maps['front'][0], maps['back'][0]); t = np.maximum(maps['front'][1], maps['back'][1])
    tgt = COL[t]; mod = COL[rr]
    diff = (rr != t)
    both = np.concatenate([mod, tgt], 0)
    Image.fromarray(np.concatenate([mod, tgt], 1)).resize((1216, 416)).save(sys.argv[2])
