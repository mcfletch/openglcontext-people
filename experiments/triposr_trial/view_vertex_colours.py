import os, sys, numpy as np, trimesh
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl'); os.environ.setdefault('EGL_PLATFORM', 'surfaceless'); os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE', '1')
sys.path.insert(0, '/workspaces/OpenGL-dev/openglcontext-people/experiments/clothes_reduce')
import glview
from PIL import Image
SP = '/tmp/claude-1000/-workspaces-OpenGL-dev/45035786-111e-4c31-addb-4a120c614166/scratchpad'
def views(path, size=420):
    m = trimesh.load(path, force='mesh', process=False)
    V = np.asarray(m.vertices, float); F = np.asarray(m.faces)
    col = np.asarray(m.visual.vertex_colors)[:, :3] / 255.0 if m.visual.kind == 'vertex' else np.full((len(V), 3), .7)
    ext = V.max(0) - V.min(0); up = int(np.argmax(ext)); centre = 0.5 * (V.max(0) + V.min(0))
    # put the tallest axis up (y)
    order = [i for i in range(3) if i != up]; V2 = np.stack([V[:, order[0]], V[:, up], V[:, order[1]]], 1) - [centre[order[0]], centre[up], centre[order[1]]]
    v = glview.Viewer(size); v.upload(V2, F); out = []
    for d in ((0, 0, 1), (1, 0, 0), (0, 0, -1)):
        dist, n, ident = v.render(d, (0, 0, 0), 0.55 * max(ext) )
        img = np.full((size, size, 3), 0.93)
        hit = ident >= 0
        fc = col[F[ident[hit]]].mean(1)
        light = np.array([0.4, 0.6, 0.7]); light /= np.linalg.norm(light); shade = 0.55 + 0.45 * np.clip(np.abs(n[hit] @ light), 0, 1)
        img[hit] = fc * shade[:, None]
        out.append((img * 255).astype(np.uint8))
    return np.hstack(out), up
if __name__ == '__main__':
    rows = []
    for n in sys.argv[2:]:
        im, up = views('%s/triposr/out_%s.glb' % (SP, n)); 
        ph = Image.open('corpus/%s/person.png' % n).convert('RGB'); ph = ph.crop((0, 0, min(ph.width // 2 if ph.width > 1.4 * ph.height else ph.width, ph.width), ph.height)).resize((int(420 * (ph.width // 2 if ph.width > 1.4 * ph.height else ph.width) / ph.height), 420))
        rows.append(np.hstack([np.asarray(ph), im])); print(n, 'up axis', up)
    W = max(r.shape[1] for r in rows)
    Image.fromarray(np.vstack([np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0)), constant_values=235) for r in rows])).save(sys.argv[1])
