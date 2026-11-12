"""Photo beside engine captures of a GLB, each capture scaled so the figure spans the photo's hair-to-sole rows."""
import sys, subprocess, numpy as np
from PIL import Image
OV = '/workspaces/OpenGL-dev/.venv/bin/oglc-view'
BG = (0.75, 0.75, 0.78)

def capture(glb, yaw, out, size=(900, 1200)):
    subprocess.run([OV, glb, '--capture', out, '--size', '%dx%d' % size, '--yaw', str(yaw), '--no-animation', '--background', '%s,%s,%s' % BG, '--frames', '6', '--margin', '1.35'],
                   check=True, capture_output=True)
    return Image.open(out).convert('RGB')

import os, char
TOP, BOTTOM = int(os.environ.get('TOP', 22)), int(os.environ.get('BOTTOM', 812))

def fitted(img, top=None, bottom=None, tile=(608, 832)):
    top = TOP if top is None else top; bottom = BOTTOM if bottom is None else bottom
    a = np.asarray(img).astype(int); bg = np.array([round(c * 255) for c in BG])
    m = np.abs(a - bg).sum(2) > 24; ys, xs = np.nonzero(m)
    crop = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    k = (bottom - top) / crop.height; crop = crop.resize((max(1, round(crop.width * k)), bottom - top), Image.LANCZOS)
    t = Image.new('RGB', tile, (191, 191, 199)); t.paste(crop, ((tile[0] - crop.width) // 2, top)); return t

if __name__ == '__main__':
    glb, out = sys.argv[1], sys.argv[2]
    photo = Image.open(char.get('sheet')).convert('RGB')
    tiles = [photo.crop((0, 0, 608, 832)), fitted(capture(glb, 0, 'cap_0.png')), photo.crop((608, 0, 1216, 832)), fitted(capture(glb, 160, 'cap_160.png'))]
    s = Image.new('RGB', (608 * 4, 832)); [s.paste(t, (608 * i, 0)) for i, t in enumerate(tiles)]; s.save(out)
