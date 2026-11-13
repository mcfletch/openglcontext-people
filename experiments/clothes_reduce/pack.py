import os, sys, numpy as np, trimesh
from PIL import Image
base = sys.argv[1]; out = sys.argv[2]
d = np.load(base + '_mesh.npz')
uv = d['uv'].astype(np.float32); uv_gltf = uv.copy(); uv_gltf[:, 1] = 1 - uv[:, 1]   # trimesh's uv has v up
mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.open(base + '.png'), normalTexture=(Image.open(base + "_n.png") if os.environ.get("NORMALS", "1") == "1" else None),
                                          metallicFactor=0.0, roughnessFactor=0.9, doubleSided=True)
m = trimesh.Trimesh(d['Q'], d['F'], vertex_normals=d['N'], process=False)
m.visual = trimesh.visual.TextureVisuals(uv=uv_gltf, material=mat)
m.export(out)
