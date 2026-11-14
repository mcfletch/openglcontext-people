import sys, time, numpy as np, torch
from PIL import Image
from tsr.system import TSR
from tsr.utils import resize_foreground
name, res = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 256
t = time.time()
model = TSR.from_pretrained("stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt")
model.renderer.set_chunk_size(8192); model.to("cpu"); print('loaded', round(time.time()-t), 's', flush=True)
img = Image.open('../in/%s.png' % name)
img = resize_foreground(img, 0.85)
arr = np.array(img).astype(np.float32) / 255.0
arr = arr[:, :, :3] * arr[:, :, 3:4] + (1 - arr[:, :, 3:4]) * 0.5
img = Image.fromarray((arr * 255).astype(np.uint8)); img.save('../in/%s_prep.png' % name)
t = time.time()
with torch.no_grad():
    codes = model([img], device="cpu")
    meshes = model.extract_mesh(codes, True, resolution=res)
print('mesh', round(time.time()-t), 's', len(meshes[0].vertices), 'verts', len(meshes[0].faces), 'faces', flush=True)
meshes[0].export('../out_%s.obj' % name)
meshes[0].export('../out_%s.glb' % name)
