"""A textured GLB for a corpus figure: python apply_bake.py NAME [NAME ...]

Reads ``corpus/NAME/work/triposg/`` ``figure.glb``, ``face_labels.npy`` (``apply_labels.py``), ``front.png``, ``back.png`` and the two masks
(``back_view.py``), fits both cameras, unwraps, bakes a 2048 atlas and writes ``atlas.png`` and ``textured.glb``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import atlas_bake
import conform
import head_graft
import labels
import numpy as np
import parametric_head
import sheets
import trimesh
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'clothes_reduce'))
import glview  # noqa: E402 the path above is needed first

CORPUS = HERE.parent / 'clothes_reduce' / 'corpus'
SIZE = 2048
NECK_FADE = 0.04  # the head pictures fade out over this length below the neck cut
HEAD_RELIEF = 0.3  # the share of its relief the head's normal map keeps: the generated face is furrowed and the photograph's is not
SKIN_CLASSES = (11, 12, 13, 14, 15)  # face, legs and arms in ``segformer_labels.CLASSES``
SKIN_GROW = 4  # the pixels the segmenter's skin is grown by: its edge is a pixel or two off
FACE_DENSITY = 3.0  # the head's sheets get nine times the texels per unit area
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
        suffix = (
            '_aligned' if entry.get('aligned') else ''
        )  # warped to the mesh's landmarks by face_cameras.py
        photos[name] = np.asarray(
            Image.open(work / f'face_{view}{suffix}.png').convert('RGB').resize((size, size), Image.LANCZOS)
        )
        masks[name] = (
            np.asarray(Image.open(work / f'face_mask_{view}{suffix}.png').resize((size, size))) > 127
        )
        cameras[name] = labels.FrontCamera(entry['scale'], entry['centre'][0], entry['centre'][1], size)
        rotations[name] = np.array(entry['rotation'])
    return photos, masks, cameras, rotations


def mirrored_views(
    photos: dict, masks: dict, cameras: dict, rotations: dict, midline: float
) -> dict[str, float]:
    """The head's missing turned view made from the other one: the entry of ``face_left`` or ``face_right`` copied from its pair, and ``{name: midline}`` for the bake.

    A turned picture is rejected where its fitted yaw is not the side it was asked for, which leaves one cheek with no head picture.  A head is nearly
    symmetric, so the other cheek's picture seen through the head reflected in its midline stands in.  Nothing is made without a restored view or where both turned views exist.
    """
    mirrors: dict[str, float] = {}
    if 'face_restore' not in photos:
        return mirrors
    for missing, present in (('face_left', 'face_right'), ('face_right', 'face_left')):
        if missing not in photos and present in photos:
            photos[missing], masks[missing] = photos[present], masks[present]
            cameras[missing], rotations[missing] = cameras[present], rotations[present]
            mirrors[missing] = midline
    return mirrors


def aligned_head(work: Path) -> bool:
    """Whether ``work`` holds a grafted head and the plane it was cut at."""
    return head_graft.figure_path(work).name == 'figure_head.glb' and (work / 'graft.json').exists()


def detail_cloud(work: Path, samples: int = 2_000_000) -> tuple[np.ndarray, np.ndarray]:
    """Points and unit normals sampled from the generated high-resolution meshes of a figure, in the figure's frame, for its normal map.

    The body is ``raw.glb``; where a head was grafted, the body above the neck plane gives way to ``head.glb`` carried through its registration.
    """
    sampled = []
    raw = trimesh.load(work / 'raw.glb', force='mesh', process=False)
    points, which = trimesh.sample.sample_surface(raw, samples, seed=7)
    sampled.append((np.asarray(points), np.asarray(raw.face_normals)[which]))
    if aligned_head(work):
        plane = json.loads((work / 'graft.json').read_text())['plane']
        registration = np.load(work / 'head_render.npz')
        head = trimesh.load(work / 'head.glb', force='mesh', process=False)
        points, which = trimesh.sample.sample_surface(head, samples, seed=8)
        rotation = np.asarray(registration['rotation'])
        carried = conform.apply_all(
            work, float(registration['scale']) * np.asarray(points) @ rotation.T + registration['shift']
        )
        normals = np.asarray(head.face_normals)[which] @ rotation.T
        below = sampled[0][0][:, 1] < plane
        sampled = [
            (sampled[0][0][below], sampled[0][1][below]),
            (carried[carried[:, 1] >= plane], normals[carried[:, 1] >= plane]),
        ]
    return np.vstack([p for p, _ in sampled]), np.vstack([n for _, n in sampled])


def side_skin(work: Path) -> dict[str, np.ndarray] | None:
    """What ``segformer_labels.py --view side`` calls skin in the side photograph, grown by ``SKIN_GROW`` pixels, for ``side`` and its mirror ``side2``; None where there is no ``labels_side.png``.

    The generated side photograph holds an arm against the torso where the mesh holds it out, and a garment must not be painted from it.
    """
    from scipy import ndimage

    path = work / 'labels_side.png'
    if not path.exists():
        return None
    skin = ndimage.binary_dilation(np.isin(np.asarray(Image.open(path)), SKIN_CLASSES), iterations=SKIN_GROW)
    return {'side': skin, 'side2': skin[:, ::-1]}


def head_faces(positions: np.ndarray, faces: np.ndarray, face_labels: np.ndarray) -> np.ndarray:
    """A boolean per face of the faces of the head: within one and three tenths of the head region's radius of its centre, and no more than nine tenths of a radius below it."""
    region = labels.head_region(positions, faces, face_labels)
    if region is None:
        return np.zeros(len(faces), bool)
    centre, radius = region
    middle = positions[faces].mean(axis=1)
    return (np.linalg.norm(middle - centre, axis=1) < 1.3 * radius) & (
        middle[:, 1] > centre[1] - 0.9 * radius
    )


def unwrap_figure(
    positions: np.ndarray, faces: np.ndarray, face_labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The atlas layout of a figure, ``sheets.unwrap_sheets`` at ``SIZE`` with the head's sheets at ``FACE_DENSITY``: what the bake and its evaluation both use."""
    return sheets.unwrap_sheets(
        positions,
        faces,
        head_faces(positions, faces, face_labels),
        resolution=SIZE,
        head_density=FACE_DENSITY,
    )


def texture_figure(name: str) -> None:
    """Bake ``name``'s photographs into an atlas and write ``atlas.png`` and ``textured.glb``."""
    work = CORPUS / name / 'work' / 'triposg'
    mesh = trimesh.load(head_graft.figure_path(work), force='mesh', process=False)
    positions, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    face_labels = np.load(head_graft.labels_path(work))
    photos = {view: np.asarray(Image.open(work / f'{view}.png').convert('RGB')) for view in VIEWS}
    masks = {view: np.asarray(Image.open(work / f'mask_{view}.png')) > 0 for view in VIEWS}
    photos['side2'], masks['side2'] = (
        photos['side'][:, ::-1],
        masks['side'][:, ::-1],
    )  # the other flank, by symmetry
    skin_pixels = side_skin(work)
    viewer = glview.Viewer(photos['front'].shape[0])
    cameras = {
        view: labels.fit_front_camera(positions @ atlas_bake.ROTATIONS[view].T, faces, masks[view], viewer)
        for view in photos
    }
    extra_photos, extra_masks, extra_cameras, rotations = face_views(work, photos['front'].shape[0])
    neck = (json.loads((work / 'graft.json').read_text())['plane'], NECK_FADE) if aligned_head(work) else None
    head = labels.head_region(positions, faces, face_labels)
    mirrors = (
        mirrored_views(extra_photos, extra_masks, extra_cameras, rotations, float(head[0][0]))
        if head is not None
        else {}
    )
    aligned = (
        'face_restore' in extra_photos and head_graft.figure_path(work).name == 'figure_head.glb'
    )  # the head picture is the one its mesh was modelled from
    photos.update(extra_photos)
    masks.update(extra_masks)
    cameras.update(extra_cameras)
    painter = (
        parametric_head.HeadPainter(work, neck[0], neck[1])
        if neck is not None and parametric_head.has_painter(work)
        else None
    )  # a head fitted to the figure's landmarks is coloured from its pictures through the cameras those landmarks give
    new_positions, new_faces, uv = unwrap_figure(positions, faces, face_labels)
    stats: dict[str, int] = {}
    sources = np.zeros((SIZE, SIZE), np.uint8)
    texture = atlas_bake.bake(
        new_positions, new_faces, uv, photos, cameras, viewer, SIZE, masks=masks, face_labels=face_labels, stats=stats,
        rotations=rotations, head=head, aligned=aligned, neck=neck, mirrors=mirrors, delight=True, sources=sources, skin_pixels=skin_pixels, painter=painter,
    )  # fmt: skip
    Image.fromarray(texture).save(work / 'atlas.png')
    Image.fromarray(sources * 60).save(
        work / 'sources.png'
    )  # which view painted each texel: 60 front or back, 120 side, 180 filled, 240 a head picture
    surface = atlas_bake.roughness_atlas(new_faces, uv, face_labels, SIZE)
    Image.fromarray(surface).save(work / 'roughness.png')
    detail_points, detail_normals = detail_cloud(work)
    relief = np.where(
        head_faces(positions, faces, face_labels), HEAD_RELIEF, 1.0
    )  # the generated head's creases are not the photograph's
    Image.fromarray(
        atlas_bake.normal_atlas(
            new_positions, new_faces, uv, detail_points, detail_normals, SIZE, face_strength=relief
        )
    ).save(work / 'normal.png')
    gltf_uv = np.stack([uv[:, 0], 1.0 - uv[:, 1]], axis=1)  # glTF's v runs down the picture
    # glTF's metallic factor defaults to 1, which renders a photograph's colours as dark metal; the factors are 1 so the maps give the values
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(texture),
        metallicRoughnessTexture=Image.fromarray(surface),
        metallicFactor=1.0,
        roughnessFactor=1.0,
        normalTexture=Image.open(work / 'normal.png'),
    )
    visual = trimesh.visual.TextureVisuals(uv=gltf_uv, material=material)
    trimesh.Trimesh(
        new_positions,
        new_faces,
        vertex_normals=atlas_bake.smooth_normals(new_positions, new_faces),
        visual=visual,
        process=False,
    ).export(work / 'textured.glb')  # without normals a viewer shades each face flat
    regions = work / 'labels.json'
    staged = work / 'labels.json.new'
    staged.write_text(
        json.dumps(
            {
                'figure': name,
                'atlas': 'atlas.png',
                'regions': labels.region_table(positions, faces, face_labels, atlas_bake.ROUGHNESS),
            },
            indent=1,
        )
    )
    os.replace(staged, regions)
    overlaps = ' '.join(f'{cameras[view].overlap:.3f}' for view in photos)
    print(name, f'cameras {overlaps}', f'texels {stats}')


if __name__ == '__main__':
    for character in sys.argv[1:]:
        texture_figure(character)
