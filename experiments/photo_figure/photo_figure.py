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
import loft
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
    """({view: the person's mask}, {view: the photograph}), each a square the height of the sheet, and that height.

    The views are the sheet's front and back and, where ``person-side.png`` lies beside the sheet, a side view.
    """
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
    side = os.path.join(os.path.dirname(person), 'person-side.png')
    if os.path.exists(side):
        picture = np.asarray(Image.open(side).convert('RGB'), np.float32)
        masks['side'] = silhouette.square(photo.foreground(picture, 1) > 0, height)
        photos['side'] = silhouette.square(picture, height)
    return masks, photos, height


def scaled(camera: silhouette.Camera, size: int) -> silhouette.Camera:
    k = size / camera.size
    return silhouette.Camera(camera.view, size, camera.scale * k, camera.cx * k, camera.ground * k)


def trunk_vertices(body) -> np.ndarray:
    """A mask over the rest body's vertices: True for those that are not an arm, a hand or a finger, which a skirt does not hang round."""
    names = [n.lower() for n in body.figure.rig.names]
    arm = np.array(
        [
            any(k in n for k in ('arm', 'hand', 'thumb', 'index', 'middle', 'ring', 'little', 'shoulder'))
            for n in names
        ]
    )
    heaviest = np.take_along_axis(body.body.bones, body.body.weights.argmax(1)[:, None], 1)[:, 0]
    return ~arm[heaviest]


def skirt(body, shape, cameras, small_masks, raster, baked, P, rows, log=print):
    """The figure wearing a lofted skirt or robe over the rows ``rows`` (first, hem) of the front mask, for the fitted ``body`` and its views."""
    import lib

    from openglcontext_people import wardrobe

    front = cameras['front']
    names, heads = list(body.figure.rig.names), body.figure.heads
    hips_y = float(heads[names.index('leftUpperLeg')][1])
    hem_y = max((front.ground - rows[1]) / front.scale, 0.02)
    top_y = hips_y + 0.10
    log('skirt from %.2f m to %.2f m' % (top_y, hem_y))
    rings = loft.profile(
        small_masks['front'],
        front,
        top_y,
        hem_y,
        body.body.rest_positions[trunk_vertices(body)],
        side=(small_masks['side'], cameras['side']) if 'side' in small_masks else None,
    )
    positions, triangles, uv = loft.loft(rings)
    picture = Image.fromarray(loft.colours(rings, baked))
    wardrobe.RECIPES['xshell'] = lib.PlacedByPart(
        positions=positions,
        triangles=triangles,
        texcoords=uv,
        image=picture,
        holds=lib.scan_holds(names, heads, positions),
        shape=body.figure.positions.copy(),
    )
    return body.dressed(shape, 'xshell')


def skirt_rows(mask: np.ndarray) -> tuple[int, int] | None:
    """The rows (first, hem) of a skirt or robe in the front ``mask``: the hips are taken at 0.53 of the person's height, and the middle line at the head."""
    rows = np.nonzero(mask.any(1))[0]
    top, bottom = rows.min(), rows.max()
    hips = int(round(bottom - 0.53 * (bottom - top)))
    head = np.nonzero(mask[top : top + max(2, int(0.08 * (bottom - top)))].any(0))[0]
    return loft.find_skirt(mask, hips, int(round(0.5 * (head.min() + head.max()))))


def build(person: str, gender: float, age: float, kind: str, size: int = 2048, log=print):
    """(the figure, its shape, the atlas as an image, the overlap of its silhouettes with the person's) for the photograph ``person``; the figure wears a skirt or robe where the silhouette shows cloth between the legs."""
    masks, photos, height = sheet_views(person)
    small = {
        v: np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((FIT_SIZE, FIT_SIZE))) > 127
        for v, m in masks.items()
    }
    robe = skirt_rows(small['front'])
    if robe:
        log('cloth hangs from row %d to row %d' % robe)
    views = bodyfit.Views(small, FIT_SIZE, ignore=robe)
    hips = int(
        round(small['front'].any(1).nonzero()[0].max() - 0.53 * np.ptp(small['front'].any(1).nonzero()[0]))
    )
    upper = bodyfit.Views(small, FIT_SIZE, ignore=(min(hips, robe[0]) if robe else hips, FIT_SIZE - 1))
    body = bodyfit.PhotoBody(gender, age)
    shape, overlap = bodyfit.fit(views, body, kind, log=log, upper=upper)
    P = body.posed(shape)
    for view, camera in views.cameras(P).items():
        log(
            '%s overlap %.3f'
            % (
                view,
                silhouette.iou(
                    views.cleared(views.raster.mask(camera, P, body.triangles), robe), views.masks[view]
                ),
            )
        )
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
                    'fallback': view == 'side',
                },
            )()
        )
    atlas = project.bake(P, body.triangles, N, body.body.mesh.texcoords, baked, size)
    body.reshape(shape)
    figure = (
        skirt(body, shape, views.cameras(P), small, views.raster, baked, P, robe, log)
        if robe
        else body.figure
    )
    return figure, shape, Image.fromarray(atlas), overlap


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('name')
    ap.add_argument('--size', type=int, default=2048)
    ap.add_argument('--build', help="the build to limit the search to, instead of the attributes file's")
    a = ap.parse_args()
    root = os.path.join(CLOTHES, 'corpus', a.name)
    with open(os.path.join(root, 'work', 'attributes.json')) as f:
        attributes = json.load(f)
    figure, shape, atlas, overlap = build(
        os.path.join(root, 'person.png'),
        attributes['gender'],
        attributes['age'],
        a.build or attributes.get('build', 'average'),
        a.size,
        log=lambda *x: print(a.name, *x, flush=True),
    )
    from openglcontext_people.export import export_glb

    out = os.path.join(root, 'work', 'photo_figure.glb')
    with open(out + '.new', 'wb') as f:
        f.write(export_glb(figure, atlas, clips=[]))
    os.replace(out + '.new', out)
    print(
        a.name,
        'overlap %.3f' % overlap,
        'weight %.2f muscle %.2f' % (shape.weight, shape.muscle),
        'wrote',
        out,
    )
