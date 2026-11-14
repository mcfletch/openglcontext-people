"""A figure from a person's photograph: a body fitted to the silhouettes, painted from the photographs.

    python photo_figure.py NAME [--size 2048]       reads clothes_reduce/corpus/NAME/{person.png,work/attributes.json}, writes work/photo_figure.glb

The body is the MakeHuman body at the gender, age and build the vision-language model reports, with the weight, muscle, proportions and limb pose
that best fit the person's silhouette; the atlas is the photographs projected onto it.  Nothing is carried over from a garment scan.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import bodyfit
import numpy as np
import project
import silhouette
from PIL import Image
from scipy import ndimage

CLOTHES = os.path.join(os.path.dirname(bodyfit.HERE), 'clothes_reduce')
sys.path.insert(0, CLOTHES)
import photo  # noqa: E402
import surface  # noqa: E402

FIT_SIZE = 416


def sheet_views(person: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int]:
    """({view: the person's mask}, {view: the photograph}), each a square the height of the sheet, and that height."""
    pix = np.asarray(Image.open(person).convert('RGB'), np.float32)
    count = photo.view_count(pix)
    mask = photo.foreground(pix, count) > 0
    height, width = mask.shape
    edge = width // count
    masks, photos = {}, {}
    for k, view in enumerate(['front', 'back'][:count]):
        lo, hi = k * edge, (k + 1) * edge if k < count - 1 else width
        masks[view] = silhouette.square(mask[:, lo:hi], height)
        photos[view] = silhouette.square(pix[:, lo:hi], height)
    return masks, photos, height


def scaled(camera: silhouette.Camera, size: int) -> silhouette.Camera:
    k = size / camera.size
    return silhouette.Camera(camera.view, size, camera.scale * k, camera.cx * k, camera.ground * k)


def build(person: str, gender: float, age: float, kind: str, size: int = 2048, log=print):
    """(the fitted body, its shape, the atlas as an image, the overlap of its silhouettes with the person's) for the photograph ``person``."""
    masks, photos, height = sheet_views(person)
    small = {
        v: np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((FIT_SIZE, FIT_SIZE))) > 127
        for v, m in masks.items()
    }
    views = bodyfit.Views(small, FIT_SIZE)
    body = bodyfit.PhotoBody(gender, age)
    shape, overlap = bodyfit.fit(views, body, kind, log=log)
    P = body.posed(shape)
    N = surface.vertex_normals(P, body.triangles)
    raster = silhouette.Rasteriser(height)
    baked = []
    for view, camera in views.cameras(P).items():
        camera = scaled(camera, height)
        depth, _ = raster.render(camera, P, body.triangles)
        baked.append(
            type(
                'View',
                (),
                {
                    'camera': camera,
                    'photo': photos[view],
                    'mask': ndimage.binary_erosion(masks[view], iterations=3),
                    'depth': depth,
                },
            )()
        )
    atlas = project.bake(P, body.triangles, N, body.body.mesh.texcoords, baked, size)
    body.reshape(shape)
    return body, shape, Image.fromarray(atlas), overlap


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('name')
    ap.add_argument('--size', type=int, default=2048)
    ap.add_argument('--build', help="the build to limit the search to, instead of the attributes file's")
    a = ap.parse_args()
    root = os.path.join(CLOTHES, 'corpus', a.name)
    with open(os.path.join(root, 'work', 'attributes.json')) as f:
        attributes = json.load(f)
    body, shape, atlas, overlap = build(
        os.path.join(root, 'person.png'),
        attributes['gender'],
        attributes['age'],
        a.build or attributes.get('build', 'average'),
        a.size,
        log=lambda *x: print(a.name, *x, flush=True),
    )
    from opengl_people.export import export_glb

    out = os.path.join(root, 'work', 'photo_figure.glb')
    with open(out + '.new', 'wb') as f:
        f.write(export_glb(body.figure, atlas, clips=[]))
    os.replace(out + '.new', out)
    print(
        a.name,
        'overlap %.3f' % overlap,
        'weight %.2f muscle %.2f' % (shape.weight, shape.muscle),
        'wrote',
        out,
    )
