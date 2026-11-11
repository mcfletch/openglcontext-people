import sys, numpy as np
from PIL import Image, ImageDraw
from fit2 import *
COL = np.array([[255,255,255],[0,255,255],[255,0,0],[0,200,0],[0,100,255],[255,255,0],[255,0,180]], np.uint8)
def render(parts, cam):
    img = Image.new('P', (W, H), 0); d = ImageDraw.Draw(img); tris = []
    for part, Q in parts:
        q = cam.project(Q); z = cam.depth(Q); c = CLS[part.name]
        for t in part.triangles: tris.append((z[t].mean() + (0.02 if part.name != 'body' else 0), c, [tuple(q[i]) for i in t]))
    for z, c, poly in sorted(tris, key=lambda a: a[0]): d.polygon(poly, fill=c)
    return np.array(img)
if __name__ == '__main__':
    m = Multi(); m.load(sys.argv[1] + '.npz')
    names = ['bg', 'skin', 'shirt', 'vest', 'apron', 'trousers', 'shoes']
    src = {'front': '../keeper.png', 'back': '../keeper.png', 'q': 'user_ref.png', 's': 'side1.png'}
    tiles = []
    for g in GROUPS:
        parts, P, J = m.skin(g, m.block[g]); cams = m.cams_of(g, m.block[g])
        for v in GROUPS[g]:
            r = render(parts, cams[v]); t = LABELS[v]
            if v == 'back': r = np.where(r == 4, 3, r)
            iou = {names[c]: (((r == c) & (t == c)).sum() / max(((r == c) | (t == c)).sum(), 1)) for c in range(1, 7)}
            sil = ((r > 0) & (t > 0)).sum() / ((r > 0) | (t > 0)).sum()
            print(v, 'sil %.3f' % sil, ' '.join('%s %.2f' % kv for kv in iou.items()))
            x0 = 0 if v == 'front' else MID if v == 'back' else 300
            x1 = MID if v == 'front' else W if v == 'back' else 916
            ref = np.array(Image.open(src[v]).convert('RGB'))
            over = (ref * 0.45 + COL[r] * 0.55).astype(np.uint8)
            tile = np.concatenate([ref[:, x0:x1], over[:, x0:x1], COL[t][:, x0:x1]], 1)
            tiles.append(Image.fromarray(tile).resize((tile.shape[1] // 3, tile.shape[0] // 3)))
    sheet = Image.new('RGB', (max(t.width for t in tiles), sum(t.height for t in tiles)), 'white')
    y = 0
    for t in tiles: sheet.paste(t, (0, y)); y += t.height
    sheet.save(sys.argv[2])
