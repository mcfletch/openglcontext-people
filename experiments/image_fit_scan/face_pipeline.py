"""The face from a portrait onto the figure's head, via landmarks found on the portrait and on a render of the head."""
import json, subprocess, numpy as np
from PIL import Image
import headrender, facebake

VIS = '/tmp/claude-1000/-workspaces-OpenGL-dev/45035786-111e-4c31-addb-4a120c614166/scratchpad/exp/vis/bin/python'

def landmarks(*paths):
    subprocess.run([VIS, 'facelm.py', *paths], check=True, capture_output=True)
    return json.load(open('face_landmarks.json'))

def portrait_colour(path='face_1.png'):
    lm = landmarks(path)[path]
    return facebake.portrait_skin_colour(Image.open(path).convert('RGB'), lm)

def apply_face(f, skin, portrait_path='face_1.png'):
    portrait = Image.open(portrait_path).convert('RGB')
    img, info = headrender.render_head(f, {'body': skin})
    info['body_index'] = [i for i, p in enumerate(f.parts) if p.name == 'body'][0]
    img.save('head_run.png')
    lms = landmarks(portrait_path, 'head_run.png')
    return facebake.bake_face(f, skin, portrait, lms[portrait_path], lms['head_run.png'], info), (portrait, lms[portrait_path], lms['head_run.png'], info)
