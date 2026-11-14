"""How much skin shows through a figure's cloth.

    python showing.py NAME [NAME ...]

The body triangles ``dress.py`` leaves in the figure are drawn with the garment from the front, back and both sides; a pixel counts as skin
showing where the body is nearer than the cloth and the cloth alone would have covered the pixel.  The share is of the pixels the cloth covers.
Neck, hands and feet lie outside the cloth's silhouette and do not count.
"""

from __future__ import annotations

import os

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
os.environ.setdefault('EGL_PLATFORM', 'surfaceless')
os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE', '1')

import glview
import numpy as np

CENTRE, EXTENT = (0.0, 1.0, 0.0), 1.2
VIEWS = {'front': (0, 0, 1), 'back': (0, 0, -1), 'left': (1, 0, 0), 'right': (-1, 0, 0)}


def skin_showing(
    body_P, body_T, cloth_P, cloth_T, views=tuple(VIEWS), size=512, viewer=None
) -> dict[str, float]:
    """Share of the cloth's pixels, per view, where body triangles are in front of it."""
    viewer = viewer or glview.Viewer(size)
    out = {}
    for view in views:
        direction = VIEWS[view]
        viewer.upload(cloth_P, cloth_T)
        cloth_depth = viewer.render(direction, CENTRE, EXTENT)[0]
        viewer.upload(np.concatenate([body_P, cloth_P]), np.concatenate([body_T, cloth_T + len(body_P)]))
        _, _, ident = viewer.render(direction, CENTRE, EXTENT)
        covered = ~np.isnan(cloth_depth)
        skin = (ident >= 0) & (ident < len(body_T)) & covered
        out[view] = float(skin.sum() / max(covered.sum(), 1))
    return out


def of_state(path: str, **kw) -> dict[str, float]:
    state = np.load(path)
    return skin_showing(state['body_P'], state['body_T'], state['scanned_P'], state['scanned_T'], **kw)


if __name__ == '__main__':
    import sys

    import pipeline

    viewer = glview.Viewer(512)
    for name in sys.argv[1:]:
        shown = of_state(os.path.join(pipeline.paths(name)[1], 'figure_state.npz'), viewer=viewer)
        print(
            '%-10s %s  worst %.3f'
            % (name, '  '.join('%s %.3f' % kv for kv in shown.items()), max(shown.values()))
        )
