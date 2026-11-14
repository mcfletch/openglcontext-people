"""A person's photograph and a body drawn in the same pixels.

The sheet holds a front view and, for most characters, a back view side by side; a side view (the camera at -x, the figure facing the right of the picture)
may follow.  Each view is padded to a square the height of the sheet so that one
orthographic window of the GL renderer covers it exactly, and ``Camera`` says which window that is: the scale in pixels per metre, the column of the
figure's middle and the row of its feet.  ``Camera.fitted`` sets those from the person's mask and a posed body, so that a body of the right height
stands where the person does.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
os.environ.setdefault('EGL_PLATFORM', 'surfaceless')
os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE', '1')

import numpy as np

#: From the figure towards each view's camera.
DIRECTIONS = {'front': (0.0, 0.0, 1.0), 'back': (0.0, 0.0, -1.0), 'side': (-1.0, 0.0, 0.0)}
#: The direction of increasing column in each view.
RIGHT = {'front': (1.0, 0.0, 0.0), 'back': (-1.0, 0.0, 0.0), 'side': (0.0, 0.0, 1.0)}


def toward(view: str, P: np.ndarray) -> np.ndarray:
    """How far each point of ``P`` lies towards the camera of ``view``."""
    return P @ np.array(DIRECTIONS[view])


@dataclass
class Camera:
    """Pixels of a square view: ``scale`` per metre, ``cx`` the column of the figure's middle (x = 0, or -x for the back view, or z = 0 for the side view), ``ground`` the row of y = 0."""

    view: str
    size: int
    scale: float
    cx: float
    ground: float

    def across(self, P: np.ndarray) -> np.ndarray:
        return P @ np.array(RIGHT[self.view])

    def project(self, P: np.ndarray) -> np.ndarray:
        """The (column, row) of each point."""
        return np.stack([self.cx + self.scale * self.across(P), self.ground - self.scale * P[:, 1]], 1)

    def window(self) -> tuple[tuple[float, float, float], float]:
        """The (centre, extent) of the orthographic window that covers exactly the square view, for ``glview.Viewer.render``."""
        extent = self.size / (2.0 * self.scale)
        u = (self.size / 2.0 - self.cx) / self.scale
        right = np.array(RIGHT[self.view])
        centre = u * right + np.array([0.0, (self.ground - self.size / 2.0) / self.scale, 0.0])
        return (float(centre[0]), float(centre[1]), float(centre[2])), extent

    @classmethod
    def fitted(cls, view: str, mask: np.ndarray, P: np.ndarray) -> Camera:
        """The camera that stands the body ``P`` (height up) in the person's ``mask``: its height matches the mask's, and the middle of its extent the mask's."""
        rows = np.nonzero(mask.any(1))[0]
        cols = np.nonzero(mask.any(0))[0]
        scale = (rows.max() - rows.min() + 1) / float(P[:, 1].max() - P[:, 1].min())
        across = P @ np.array(RIGHT[view])
        cx = 0.5 * (cols.min() + cols.max() + 1) - scale * 0.5 * (across.min() + across.max())
        return cls(view, mask.shape[0], scale, cx, rows.max() + 1 + scale * P[:, 1].min())


class Rasteriser:
    """Silhouettes and depth of a triangle mesh in a ``Camera``'s pixels, from the GL renderer."""

    def __init__(self, size: int) -> None:
        import glview

        self.size = size
        self.viewer = glview.Viewer(size)

    def render(self, camera: Camera, P: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(the height of the nearest surface towards the viewer, NaN where nothing is drawn; the triangle at each pixel, -1 where nothing is)."""
        self.viewer.upload(np.asarray(P, np.float32), np.asarray(T, np.uint32))
        centre, extent = camera.window()
        dist, _, ident = self.viewer.render(DIRECTIONS[camera.view], centre, extent)
        return dist, ident

    def mask(self, camera: Camera, P: np.ndarray, T: np.ndarray) -> np.ndarray:
        return self.render(camera, P, T)[1] >= 0


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def square(array: np.ndarray, size: int) -> np.ndarray:
    """``array`` (rows, columns, ...) centred in a ``size`` by ``size`` square, padded with zeros, or its middle if it is wider."""
    rows, cols = array.shape[:2]
    out = np.zeros((size, size) + array.shape[2:], array.dtype)
    r0, c0 = (size - rows) // 2, (size - cols) // 2
    src = array[max(-r0, 0) : max(-r0, 0) + min(rows, size), max(-c0, 0) : max(-c0, 0) + min(cols, size)]
    out[max(r0, 0) : max(r0, 0) + src.shape[0], max(c0, 0) : max(c0, 0) + src.shape[1]] = src
    return out
