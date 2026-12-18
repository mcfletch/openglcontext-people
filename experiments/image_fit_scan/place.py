import sys, numpy as np
from scipy.spatial import cKDTree
from align import *
from openglcontext_people.export import export_glb

def unpose(m, x, K=6):
    P, p = m.posed(x)
    body = m.body
    Rb = np.einsum('vkij,vk->vij', p.rotation[body.bones], body.weights)          # blended rotation per body vertex
    tb = np.einsum('vki,vk->vi', p.offset[body.bones], body.weights)
    Cp = C * x[0] + x[1:4]
    dist, idx = cKDTree(P).query(Cp, k=K)
    w = 1.0 / np.maximum(dist, 1e-4) ** 2; w /= w.sum(1, keepdims=True)
    M = np.einsum('ck,ckij->cij', w, Rb[idx]); t = np.einsum('ck,cki->ci', w, tb[idx])
    return np.linalg.solve(M, (Cp - t)[:, :, None])[:, :, 0]

if __name__ == '__main__':
    x = np.load(sys.argv[1]); m = ScanFit(); m.shape(x)
    Cn = unpose(m, x)
    uv = np.column_stack([UV[:, 0], 1.0 - UV[:, 1]]).astype(np.float32)
    wardrobe.RECIPES['xplaced'] = Placed(positions=Cn, triangles=T, texcoords=uv, image=IMG)
    spec = dict(SPEC, over='xplaced', hair=sys.argv[3] if len(sys.argv) > 3 else 'plait_red')
    f = make(spec)
    f.reshape(Macros(gender=char.get('gender'), african=0.0, asian=0.0, caucasian=1.0, age=char.get('age'), weight=x[NV], muscle=char.get('muscle'), height=0.5, proportions=0.5), dict(zip(DETAILS, x[NV + 1:])))
    print([(p.name, len(p.triangles)) for p in f.parts])
    open(sys.argv[2] + '.glb', 'wb').write(export_glb(f, None, clips=[]))
