"""A textured GLB for a corpus figure: python apply_bake.py NAME [NAME ...]

Reads ``corpus/NAME/work/triposg/`` ``figure.glb``, ``face_labels.npy`` (``apply_labels.py``), ``front.png``, ``back.png`` and the two masks
(``back_view.py``), fits both cameras, unwraps, bakes a 2048 atlas and writes ``atlas.png`` and ``textured.glb``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import atlas_bake
import labels
import numpy as np
import trimesh
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'clothes_reduce'))
import glview  # noqa: E402 the path above is needed first

CORPUS = HERE.parent / 'clothes_reduce' / 'corpus'
SIZE = 2048


def texture_figure(name: str) -> None:
    """Bake ``name``'s photographs into an atlas and write ``atlas.png`` and ``textured.glb``."""
    work = CORPUS / name / 'work' / 'triposg'
    mesh = trimesh.load(work / 'figure.glb', force='mesh', process=False)
    positions, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    face_labels = np.load(work / 'face_labels.npy')
    photos = {view: np.asarray(Image.open(work / f'{view}.png').convert('RGB')) for view in ('front', 'back')}
    masks = {view: np.asarray(Image.open(work / f'mask_{view}.png')) > 0 for view in ('front', 'back')}
    viewer = glview.Viewer(photos['front'].shape[0])
    cameras = {
        'front': labels.fit_front_camera(positions, faces, masks['front'], viewer),
        'back': labels.fit_front_camera(positions * atlas_bake.TURN, faces, masks['back'], viewer),
    }
    new_positions, new_faces, uv = atlas_bake.unwrap(positions, faces, face_labels, resolution=SIZE)
    texture = atlas_bake.bake(new_positions, new_faces, uv, photos, cameras, viewer, SIZE, masks=masks)
    Image.fromarray(texture).save(work / 'atlas.png')
    gltf_uv = np.stack([uv[:, 0], 1.0 - uv[:, 1]], axis=1)  # glTF's v runs down the picture
    # glTF's metallic factor defaults to 1, which renders a photograph's colours as dark metal
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(texture), metallicFactor=0.0, roughnessFactor=0.85
    )
    visual = trimesh.visual.TextureVisuals(uv=gltf_uv, material=material)
    trimesh.Trimesh(new_positions, new_faces, visual=visual, process=False).export(work / 'textured.glb')
    print(name, f'cameras {cameras["front"].overlap:.3f} {cameras["back"].overlap:.3f}', f'{len(new_positions)} vertices')


if __name__ == '__main__':
    for character in sys.argv[1:]:
        texture_figure(character)
