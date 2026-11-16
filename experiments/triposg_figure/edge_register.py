"""Registering a picture to a render of the mesh by their edges.

A head picture is warped onto the mesh by landmarks and the outline, which leave out whatever has neither: the ears, the hairline, the folds of a collar.  The edges of the
picture and of a render of the mesh show those structures, and where they lie apart the offset can be read from them.  ``register`` matches patches of one edge map to the
other with normalised cross-correlation, coarse then fine, and carries the matches over the image as a smooth, fold-free displacement; ``agreement`` is the correlation of two
edge maps, a number for how well a picture lies on its mesh.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

__all__ = ['agreement', 'edge_map', 'outside', 'register', 'warp']

#: (patch half-side, search radius, blur of the edge maps, grid step, smoothing of the field), all in pixels, coarse first
LEVELS = (
    (48, 48, 3.0, 32, 36.0),
    (24, 14, 1.5, 12, 14.0),
)
MINIMUM_SCORE = 0.3  # the correlation below which a patch's match is not used
FOLD = 0.3  # the area scale the field's local mapping stays above


def edge_map(image: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    """The gradient magnitude of ``image`` (H, W) smoothed by ``sigma``, as a share of its 99th percentile."""
    smooth = ndimage.gaussian_filter(np.asarray(image, float), sigma)
    magnitude = np.hypot(ndimage.sobel(smooth, 0), ndimage.sobel(smooth, 1))
    return magnitude / max(float(np.percentile(magnitude, 99)), 1e-9)


def agreement(reference: np.ndarray, moving: np.ndarray, region: np.ndarray, sigma: float = 1.5) -> float:
    """The correlation, in [-1, 1], of the two edge maps over ``region`` (a boolean image), after a blur of ``sigma`` that forgives a pixel or two."""
    a = ndimage.gaussian_filter(reference, sigma)[region]
    b = ndimage.gaussian_filter(moving, sigma)[region]
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-12))


def warp(image: np.ndarray, field: np.ndarray) -> np.ndarray:
    """``image`` (H, W or H, W, C) resampled so the result at p is the image at p + field[p], ``field`` (H, W, 2) in (column, row) pixels."""
    height, width = field.shape[:2]
    rows, columns = np.mgrid[:height, :width]
    source = [rows + field[..., 1], columns + field[..., 0]]
    if image.ndim == 2:
        return ndimage.map_coordinates(image, source, order=3, mode='nearest')
    return np.stack(
        [
            ndimage.map_coordinates(image[..., c], source, order=3, mode='nearest')
            for c in range(image.shape[2])
        ],
        axis=-1,
    )


def outside(polygon: np.ndarray, shape: tuple[int, int], grow: int = 8, feather: float = 6.0) -> np.ndarray:
    """A weight (H, W) that is 0 inside ``polygon`` ((N, 2) column and row pixels) grown by ``grow`` pixels and rises to 1 over about two ``feather`` pixels beyond it.

    It keeps a correction to the outside of a region: the interior of a face, where landmarks have already placed the picture, is left as it is.
    """
    from PIL import Image, ImageDraw

    image = Image.new('L', (shape[1], shape[0]), 0)
    ImageDraw.Draw(image).polygon([(float(x), float(y)) for x, y in polygon], fill=1)
    inside = (
        ndimage.binary_dilation(np.asarray(image) > 0, iterations=grow) if grow else np.asarray(image) > 0
    )
    return np.clip(1.0 - 2.0 * ndimage.gaussian_filter(inside.astype(float), feather), 0.0, 1.0)


def register(
    reference: np.ndarray, moving: np.ndarray, region: np.ndarray, levels: tuple = LEVELS
) -> np.ndarray:
    """The (H, W, 2) displacement in (column, row) pixels that, read from ``moving``, lays it on ``reference``: ``moving(p + field[p]) ~ reference(p)``.

    Both are edge maps.  Patches whose centres lie in ``region`` are matched by normalised cross-correlation inside a search window, coarse to fine, each level
    working on the maps as the one before moved them.  Matches below ``MINIMUM_SCORE`` count for nothing, and where there are none the field falls to nothing.
    """
    field = np.zeros(reference.shape + (2,))
    current = moving
    for half, search, blur, step, smoothing in levels:
        ref, mov = ndimage.gaussian_filter(reference, blur), ndimage.gaussian_filter(current, blur)
        rows, columns = np.mgrid[
            half + search : reference.shape[0] - half - search : step,
            half + search : reference.shape[1] - half - search : step,
        ]
        centres = np.column_stack([columns.ravel(), rows.ravel()])
        centres = centres[region[centres[:, 1], centres[:, 0]]]
        shifts, scores = _match(ref, mov, centres, half, search)
        step_field = _smooth(centres, shifts, scores, reference.shape, smoothing)
        # the level's field moves the picture as it stood; the total reads the earlier field where this one lands
        moved = np.stack([warp(field[..., k], step_field) for k in (0, 1)], axis=-1)
        field = step_field + moved
        current = warp(moving, field)
    return field


def _match(
    reference: np.ndarray, moving: np.ndarray, centres: np.ndarray, half: int, search: int
) -> tuple[np.ndarray, np.ndarray]:
    """The (N, 2) shift and (N,) correlation of each patch of ``reference`` at ``centres`` against ``moving``: the offset within ``search`` where ``moving`` agrees best."""
    padded = np.pad(moving, half + search)
    count = (2 * half) ** 2
    shifts, scores = np.zeros((len(centres), 2)), np.zeros(len(centres))
    for k, (x, y) in enumerate(centres):
        patch = reference[y - half : y + half, x - half : x + half]
        if patch.std() < 0.02:
            continue
        window = padded[y : y + 2 * (half + search), x : x + 2 * (half + search)]
        centred = patch - patch.mean()
        numerator = fftconvolve(window, centred[::-1, ::-1], mode='valid')[: 2 * search + 1, : 2 * search + 1]
        total = (
            ndimage.uniform_filter(window, 2 * half, mode='constant')[
                half : half + 2 * search + 1, half : half + 2 * search + 1
            ]
            * count
        )
        squares = (
            ndimage.uniform_filter(window**2, 2 * half, mode='constant')[
                half : half + 2 * search + 1, half : half + 2 * search + 1
            ]
            * count
        )
        variance = np.maximum(squares - total**2 / count, 1e-9)
        correlation = numerator / np.sqrt(variance * (centred**2).sum())
        row, column = np.unravel_index(np.argmax(correlation), correlation.shape)
        shifts[k] = (column - search, row - search)
        scores[k] = correlation[row, column]
    return shifts, scores


def _smooth(
    centres: np.ndarray, shifts: np.ndarray, scores: np.ndarray, shape: tuple[int, int], sigma: float
) -> np.ndarray:
    """The (H, W, 2) field that is the matches' shifts weighted by how well each correlated and smoothed by ``sigma``, falling to nothing far from any match.

    The smoothing is raised until no part of the field folds.
    """
    weight = np.maximum(scores - MINIMUM_SCORE, 0.0) ** 2
    if weight.sum() == 0.0:
        return np.zeros(shape + (2,))
    for _ in range(5):
        mass = np.zeros(shape)
        mass[centres[:, 1], centres[:, 0]] = weight
        reach = ndimage.gaussian_filter(mass, sigma)
        field = np.zeros(shape + (2,))
        for k in (0, 1):
            moved = np.zeros(shape)
            moved[centres[:, 1], centres[:, 0]] = weight * shifts[:, k]
            field[..., k] = ndimage.gaussian_filter(moved, sigma) / (
                reach + 0.1 * max(float(reach.max()), 1e-12)
            )
        d_column, d_row = np.gradient(field, axis=1), np.gradient(field, axis=0)
        area = (1.0 + d_column[..., 0]) * (1.0 + d_row[..., 1]) - d_column[..., 1] * d_row[..., 0]
        if area.min() > FOLD:
            break
        sigma *= 1.5
    return field
