import sys, numpy as np, trimesh, xatlas
from PIL import Image
from scipy import ndimage
from opengl_decimate import simplify, SimplifyOptions
import os; MIRROR = os.environ.get("MIRROR", "1") == "1"
COUNT = int(sys.argv[1]); OUT = sys.argv[2]; SIZE = 1024
src = trimesh.load('/workspaces/OpenGL-dev/redhead-clothes.glb', force='mesh')
tex = np.asarray(src.visual.material.baseColorTexture.convert('RGB'))
P = np.asarray(src.vertices, np.float32); T = np.asarray(src.faces, np.uint32)
r = simplify({'POSITION': P}, T.ravel(), SimplifyOptions(
    target_count=COUNT, weld_tolerance=1e-5, drop_components_below=float(sys.argv[3]) if len(sys.argv) > 3 else 0.0,
    boundary_weight=2.0, recompute_normals=True))
Q = np.asarray(r.attributes['POSITION'], np.float64); F = np.asarray(r.indices).reshape(-1, 3).astype(np.uint32)
print('decimated', len(Q), len(F))
vm, idx, uv = xatlas.parametrize(Q.astype(np.float32), F)
uv = uv.copy(); uv[:, 1] = 1.0 - uv[:, 1]   # glTF's v runs down the picture
# xatlas mirrors some charts. Mirror each back so every chart is wound the way an exporter writes it (clockwise in
# v-down space), which keeps one tangent frame handedness over the whole mesh.
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
Fx = idx.astype(np.int64)
link = coo_matrix((np.ones(len(Fx) * 2), (np.repeat(Fx[:, 0], 2), np.stack([Fx[:, 1], Fx[:, 2]], 1).ravel())), shape=(len(uv),) * 2)
_, vchart = connected_components(link, directed=False); fchart = vchart[Fx[:, 0]]
ea, eb = uv[Fx[:, 1]] - uv[Fx[:, 0]], uv[Fx[:, 2]] - uv[Fx[:, 0]]; sarea = ea[:, 0] * eb[:, 1] - ea[:, 1] * eb[:, 0]
mirrored = 0
for ch in np.unique(fchart):
    fs = fchart == ch
    if MIRROR and sarea[fs].sum() > 0:                      # counter-clockwise: mirror u about the chart's own centre
        vs = np.unique(Fx[fs]); lo, hi = uv[vs, 0].min(), uv[vs, 0].max(); uv[vs, 0] = lo + hi - uv[vs, 0]; mirrored += 1
print('charts', len(np.unique(fchart)), 'mirrored', mirrored)
Q2 = Q[vm]; F2 = idx.astype(np.int64); print('unwrapped', len(Q2), len(F2), 'uv', uv.min(), uv.max())
# rasterise new triangles in UV space to find the 3D position and normal of each texel
n_f = np.cross(Q2[F2[:,1]]-Q2[F2[:,0]], Q2[F2[:,2]]-Q2[F2[:,0]])
vn = np.zeros_like(Q2); 
for k in range(3): np.add.at(vn, F2[:,k], n_f)
vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
pos = np.zeros((SIZE, SIZE, 3)); nrm = np.zeros((SIZE, SIZE, 3)); cov = np.zeros((SIZE, SIZE), bool)
px = uv * SIZE
for f in F2:
    p = px[f]; x0, x1 = int(np.floor(p[:,0].min())), int(np.ceil(p[:,0].max())); y0, y1 = int(np.floor(p[:,1].min())), int(np.ceil(p[:,1].max()))
    gx, gy = np.meshgrid(np.arange(x0, x1+1)+.5, np.arange(y0, y1+1)+.5)
    d = (p[1,1]-p[2,1])*(p[0,0]-p[2,0]) + (p[2,0]-p[1,0])*(p[0,1]-p[2,1])
    if abs(d) < 1e-12: continue
    a = ((p[1,1]-p[2,1])*(gx-p[2,0]) + (p[2,0]-p[1,0])*(gy-p[2,1])) / d
    b = ((p[2,1]-p[0,1])*(gx-p[2,0]) + (p[0,0]-p[2,0])*(gy-p[2,1])) / d
    c = 1-a-b; ok = (a>=-.02)&(b>=-.02)&(c>=-.02)
    ys, xs = (gy[ok]-.5).astype(int), (gx[ok]-.5).astype(int); m = (ys>=0)&(ys<SIZE)&(xs>=0)&(xs<SIZE)
    A, B, C = a[ok][m], b[ok][m], c[ok][m]; ys, xs = ys[m], xs[m]
    pos[ys, xs] = A[:,None]*Q2[f[0]] + B[:,None]*Q2[f[1]] + C[:,None]*Q2[f[2]]
    nrm[ys, xs] = A[:,None]*vn[f[0]] + B[:,None]*vn[f[1]] + C[:,None]*vn[f[2]]; cov[ys, xs] = True
# colour and normal from the nearest point on the original surface
ys, xs = np.nonzero(cov); pts = pos[ys, xs]
from scipy.spatial import cKDTree
rng = np.random.default_rng(0); area = src.area_faces; per = 40
fid = np.repeat(np.arange(len(src.faces)), per)
r1, r2 = rng.random(len(fid)), rng.random(len(fid)); flip = r1 + r2 > 1; r1[flip], r2[flip] = 1-r1[flip], 1-r2[flip]
sb = np.column_stack([1-r1-r2, r1, r2]); sp = (src.triangles[fid] * sb[:, :, None]).sum(1)
_, near = cKDTree(sp).query(pts); tri = fid[near]; bary = sb[near]
suv = (src.visual.uv[src.faces[tri]] * bary[:, :, None]).sum(1)
H, W = tex.shape[:2]
col = tex[np.clip(((1-suv[:,1])*H).astype(int), 0, H-1), np.clip((suv[:,0]*W).astype(int), 0, W-1)]
img = np.zeros((SIZE, SIZE, 3), np.uint8); img[ys, xs] = col
# bleed colour past the island edges so mip-mapping does not pull in black
dist, (iy, ix) = ndimage.distance_transform_edt(~cov, return_indices=True)
img = img[iy, ix]
Image.fromarray(img[::-1] if False else img).save(OUT + '.png')
# tangent-space normal map: the original's normal at the nearest point, expressed in the new surface's frame
on = np.asarray(src.vertex_normals)[src.faces[tri]]; on = (on * bary[:, :, None]).sum(1); on /= np.maximum(np.linalg.norm(on, axis=1, keepdims=True), 1e-12)
# per-vertex tangent from UV derivatives of the new mesh
e1 = Q2[F2[:,1]]-Q2[F2[:,0]]; e2 = Q2[F2[:,2]]-Q2[F2[:,0]]; d1 = uv[F2[:,1]]-uv[F2[:,0]]; d2 = uv[F2[:,2]]-uv[F2[:,0]]
den = d1[:,0]*d2[:,1]-d2[:,0]*d1[:,1]; den = np.where(np.abs(den)<1e-12, 1e-12, den)
tf = (e1*d2[:,1:2]-e2*d1[:,1:2])/den[:,None]
bf = -(e2*d1[:,0:1]-e1*d2[:,0:1])/den[:,None]
tv = np.zeros_like(Q2); bv = np.zeros_like(Q2)
for k in range(3): np.add.at(tv, F2[:,k], tf); np.add.at(bv, F2[:,k], bf)
tv -= vn*(tv*vn).sum(1, keepdims=True); tv /= np.maximum(np.linalg.norm(tv, axis=1, keepdims=True), 1e-12)
# texel frames, rasterised the same way
tt = np.zeros((SIZE, SIZE, 3)); bb = np.zeros((SIZE, SIZE, 3))
for f in F2:
    p = px[f]; x0, x1 = int(np.floor(p[:,0].min())), int(np.ceil(p[:,0].max())); y0, y1 = int(np.floor(p[:,1].min())), int(np.ceil(p[:,1].max()))
    gx, gy = np.meshgrid(np.arange(x0, x1+1)+.5, np.arange(y0, y1+1)+.5)
    d = (p[1,1]-p[2,1])*(p[0,0]-p[2,0]) + (p[2,0]-p[1,0])*(p[0,1]-p[2,1])
    if abs(d) < 1e-12: continue
    a = ((p[1,1]-p[2,1])*(gx-p[2,0]) + (p[2,0]-p[1,0])*(gy-p[2,1])) / d
    b = ((p[2,1]-p[0,1])*(gx-p[2,0]) + (p[0,0]-p[2,0])*(gy-p[2,1])) / d
    c = 1-a-b; ok = (a>=-.02)&(b>=-.02)&(c>=-.02)
    yy, xx = (gy[ok]-.5).astype(int), (gx[ok]-.5).astype(int); m = (yy>=0)&(yy<SIZE)&(xx>=0)&(xx<SIZE)
    tt[yy[m], xx[m]] = a[ok][m][:,None]*tv[f[0]] + b[ok][m][:,None]*tv[f[1]] + c[ok][m][:,None]*tv[f[2]]
    bb[yy[m], xx[m]] = a[ok][m][:,None]*bv[f[0]] + b[ok][m][:,None]*bv[f[1]] + c[ok][m][:,None]*bv[f[2]]
N = nrm[ys, xs]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
Tn = tt[ys, xs]; Tn -= N*(Tn*N).sum(1, keepdims=True); Tn /= np.maximum(np.linalg.norm(Tn, axis=1, keepdims=True), 1e-12)
Bn = bb[ys, xs]; Bn -= N*(Bn*N).sum(1, keepdims=True); Bn -= Tn*(Bn*Tn).sum(1, keepdims=True); Bn /= np.maximum(np.linalg.norm(Bn, axis=1, keepdims=True), 1e-12)
print('B agrees with cross(N,T):', float(((np.cross(N, Tn)*Bn).sum(1) > 0).mean()))
loc = np.column_stack([(on*Tn).sum(1), (on*Bn).sum(1), (on*N).sum(1)])
loc[:, 2] = np.maximum(loc[:, 2], 0.2); loc /= np.linalg.norm(loc, axis=1, keepdims=True)
nm = np.zeros((SIZE, SIZE, 3)); nm[..., 2] = 1; nm[ys, xs] = loc
nm = ndimage.gaussian_filter(nm, (0.8, 0.8, 0)); nm /= np.maximum(np.linalg.norm(nm, axis=2, keepdims=True), 1e-9)
nm = nm[iy, ix] if False else nm
Image.fromarray(((nm*.5+.5)*255).astype(np.uint8)).save(OUT + '_n.png')
np.savez(OUT + '_mesh.npz', Q=Q2, F=F2, uv=uv, N=vn)
print('done')
