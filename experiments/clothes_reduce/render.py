import sys, numpy as np, trimesh
from PIL import Image
def render(path, view, size=700):
    m = trimesh.load(path, force='mesh')
    tex = np.asarray(m.visual.material.baseColorTexture.convert('RGB'))
    V = np.asarray(m.vertices); UV = np.asarray(m.visual.uv); F = np.asarray(m.faces)
    c, s = (1, 0) if view == 'front' else (-1, 0)
    if view == 'back': V = V * [-1, 1, -1]
    if view == 'side': V = V[:, [2, 1, 0]] * [1, 1, -1] if False else np.column_stack([V[:,2], V[:,1], -V[:,0]])
    lo = np.array([-0.75, 0.0]); y0, y1 = V[:,1].min(), V[:,1].max()
    sc = size / (y1 - y0) * 0.95
    X = (V[:,0] * sc + size/2); Y = size - (V[:,1] - y0) * sc - size*0.025
    img = np.full((size, size, 3), 235, np.uint8); zb = np.full((size, size), -1e9)
    H, W = tex.shape[:2]
    for f in F:
        p = np.column_stack([X[f], Y[f]]); z = V[f, 2]
        x0, x1 = int(max(p[:,0].min(), 0)), int(min(p[:,0].max()+1, size-1))
        y0_, y1_ = int(max(p[:,1].min(), 0)), int(min(p[:,1].max()+1, size-1))
        if x1 <= x0 or y1_ <= y0_: continue
        gx, gy = np.meshgrid(np.arange(x0, x1+1)+.5, np.arange(y0_, y1_+1)+.5)
        d = (p[1,1]-p[2,1])*(p[0,0]-p[2,0]) + (p[2,0]-p[1,0])*(p[0,1]-p[2,1])
        if abs(d) < 1e-9: continue
        a = ((p[1,1]-p[2,1])*(gx-p[2,0]) + (p[2,0]-p[1,0])*(gy-p[2,1])) / d
        b = ((p[2,1]-p[0,1])*(gx-p[2,0]) + (p[0,0]-p[2,0])*(gy-p[2,1])) / d
        cc = 1 - a - b; ins = (a >= 0) & (b >= 0) & (cc >= 0)
        zz = a*z[0] + b*z[1] + cc*z[2]
        sub = zb[y0_:y1_+1, x0:x1+1]; ok = ins & (zz > sub)
        u = a*UV[f[0],0] + b*UV[f[1],0] + cc*UV[f[2],0]; v = a*UV[f[0],1] + b*UV[f[1],1] + cc*UV[f[2],1]
        col = tex[np.clip(((1-v)*H).astype(int), 0, H-1), np.clip((u*W).astype(int), 0, W-1)]
        sub[ok] = zz[ok]; img[y0_:y1_+1, x0:x1+1][ok] = col[ok]
    return img
if __name__ == '__main__':
    out = sys.argv[1]; paths = sys.argv[2:]
    rows = [np.hstack([render(p, v) for v in ('front', 'back', 'side')]) for p in paths]
    Image.fromarray(np.vstack(rows)).save(out)
