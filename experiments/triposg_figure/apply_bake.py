"""A textured GLB for a corpus figure: python apply_bake.py NAME [NAME ...]

Reads ``corpus/NAME/work/triposg/`` ``figure.glb``, ``face_labels.npy`` (``apply_labels.py``), ``front.png``, ``back.png`` and the two masks
(``back_view.py``), fits both cameras, unwraps, bakes a 2048 atlas and writes ``atlas.png`` and ``textured.glb``.
"""

from __future__ import annotations

import json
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
VIEWS = ('front', 'back', 'side')


def face_views(work: Path, size: int) -> tuple[dict, dict, dict, dict]:
    """(photos, masks, cameras, rotations) of the usable generated head pictures of a figure, each scaled to ``size``; empty where there are none."""
    photos, masks, cameras, rotations = {}, {}, {}, {}
    fitted = work / 'face_cameras.json'
    if not fitted.exists():
        return photos, masks, cameras, rotations
    for view, entry in json.loads(fitted.read_text()).items():
        if not isinstance(entry, dict) or not entry.get('usable'):
            continue
        name = f'face_{view}'
        photos[name] = np.asarray(Image.open(work / f'face_{view}.png').convert('RGB').resize((size, size), Image.LANCZOS))
        masks[name] = np.asarray(Image.open(work / f'face_mask_{view}.png').resize((size, size))) > 127
        cameras[name] = labels.FrontCamera(entry['scale'], entry['centre'][0], entry['centre'][1], size)
        rotations[name] = np.array(entry['rotation'])
    return photos, masks, cameras, rotations


def head_region(positions: np.ndarray, faces: np.ndarray, face_labels: np.ndarray) -> tuple[np.ndarray, float] | None:
    """(centre, radius) of the head: the face-labelled surface's middle, and 1.7 times the distance within which 95 per cent of it lies."""
    face = np.unique(faces[face_labels == 11])
    if len(face) < 20:
        return None
    centre = positions[face].mean(axis=0)
    return centre, 1.7 * float(np.percentile(np.linalg.norm(positions[face] - centre, axis=1), 95))


def texture_figure(name: str) -> None:
    """Bake ``name``'s photographs into an atlas and write ``atlas.png`` and ``textured.glb``."""
    work = CORPUS / name / 'work' / 'triposg'
    mesh = trimesh.load(work / 'figure.glb', force='mesh', process=False)
    positions, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    face_labels = np.load(work / 'face_labels.npy')
    photos = {view: np.asarray(Image.open(work / f'{view}.png').convert('RGB')) for view in VIEWS}
    masks = {view: np.asarray(Image.open(work / f'mask_{view}.png')) > 0 for view in VIEWS}
    photos['side2'], masks['side2'] = photos['side'][:, ::-1], masks['side'][:, ::-1]  # the other flank, by symmetry
    viewer = glview.Viewer(photos['front'].shape[0])
    cameras = {
        view: labels.fit_front_camera(positions @ atlas_bake.ROTATIONS[view].T, faces, masks[view], viewer) for view in photos
    }
    extra_photos, extra_masks, extra_cameras, rotations = face_views(work, photos['front'].shape[0])
    photos.update(extra_photos)
    masks.update(extra_masks)
    cameras.update(extra_cameras)
    new_positions, new_faces, uv = atlas_bake.unwrap(positions, faces, face_labels, resolution=SIZE)
    stats: dict[str, int] = {}
    texture = atlas_bake.bake(
        new_positions, new_faces, uv, photos, cameras, viewer, SIZE, masks=masks, face_labels=face_labels, stats=stats,
        rotations=rotations, head=head_region(positions, faces, face_labels),
    )  # fmt: skip
    Image.fromarray(texture).save(work / 'atlas.png')
    surface = atlas_bake.roughness_atlas(new_faces, uv, face_labels, SIZE)
    Image.fromarray(surface).save(work / 'roughness.png')
    gltf_uv = np.stack([uv[:, 0], 1.0 - uv[:, 1]], axis=1)  # glTF's v runs down the picture
    # glTF's metallic factor defaults to 1, which renders a photograph's colours as dark metal; the factors are 1 so the maps give the values
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(texture),
        metallicRoughnessTexture=Image.fromarray(surface),
        metallicFactor=1.0,
        roughnessFactor=1.0,
    )
    visual = trimesh.visual.TextureVisuals(uv=gltf_uv, material=material)
    trimesh.Trimesh(new_positions, new_faces, visual=visual, process=False).export(work / 'textured.glb')
    overlaps = ' '.join(f'{cameras[view].overlap:.3f}' for view in photos)
    print(name, f'cameras {overlaps}', f'texels {stats}')


if __name__ == '__main__':
    for character in sys.argv[1:]:
        texture_figure(character)
