"""Taking the shadows out of the skin of a head picture.

A photograph of a face carries its lighting: eye sockets, the sides of the nose, dimples and the underside of the chin are darker than the skin
round them.  Baked onto a mesh that is lit again, the shadows count twice.  ``delight_skin`` lifts each skin pixel that is darker than the
skin tone around it back toward that tone.  The skin is the face outline of MediaPipe's landmarks less the eyes, brows and lips, which
keep their darkness; the tone around a pixel is a wide blur of the skin's lightness that leaves out everything that is not skin.
"""

from __future__ import annotations

import numpy as np

__all__ = ['FACE_OVAL', 'delight_skin', 'skin_mask']

# indices into MediaPipe's 468 face landmarks, in order round each outline
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]  # fmt: skip
LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_BROW = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
RIGHT_BROW = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
KEEP_DARK = (LEFT_EYE, RIGHT_EYE, LEFT_BROW, RIGHT_BROW, LIPS)
SKIN_CHROMA = 14.0  # CIE Lab a-b distance from the skin's median chroma beyond which a pixel inside the outline is not skin
SKIN_DARK = 40.0  # CIE lightness below the skin's median beyond which a pixel inside the outline is not skin


def _polygon(landmarks: np.ndarray, indices: list[int], shape: tuple[int, int]) -> np.ndarray:
    """A boolean image, True inside the polygon through the (column, row) landmarks at ``indices``."""
    from PIL import Image, ImageDraw

    canvas = Image.new('L', (shape[1], shape[0]), 0)
    ImageDraw.Draw(canvas).polygon([tuple(point) for point in landmarks[indices, :2]], fill=255)
    return np.asarray(canvas) > 0


def skin_mask(landmarks: np.ndarray, shape: tuple[int, int], margin: int = 6) -> np.ndarray:
    """The face outline of ``landmarks`` (N, 2 or 3, in pixels) as a boolean image of ``shape``, without the eyes, brows and lips grown by ``margin`` pixels."""
    from scipy.ndimage import binary_dilation, binary_erosion

    skin = binary_erosion(_polygon(landmarks, FACE_OVAL, shape), iterations=margin)
    for outline in KEEP_DARK:
        skin &= ~binary_dilation(_polygon(landmarks, outline, shape), iterations=margin)
    return skin


def delight_skin(
    picture: np.ndarray,
    landmarks: np.ndarray,
    strength: float = 0.6,
    feature: float = 0.09,
    tolerance: float = 3.0,
    limit: float = 14.0,
) -> np.ndarray:
    """``picture`` (H, W, 3 uint8) with the skin's shadows lifted toward the skin tone round them.

    The skin tone is the skin's lightness with every dark feature narrower than ``feature`` (a share of the picture's side) filled in by a
    grey-scale closing, then smoothed; a broad turn into shadow, the cheek going away from the light, is wider than that and stays.  A skin pixel
    below the tone by more than ``tolerance`` (CIE lightness) is lifted by ``strength`` of the shortfall, by at most ``limit``; the lift fades out over a few pixels at the edge of the skin so no outline shows.  Hue and chroma are
    the picture's.
    """
    from atlas_bake import _lab, _rgb
    from scipy.ndimage import gaussian_filter, grey_closing

    skin = skin_mask(landmarks, picture.shape[:2])
    if skin.sum() < 100:
        return picture
    lab = _lab(picture.astype(np.float64).reshape(-1, 3)).reshape(picture.shape)
    typical = np.median(lab[skin], axis=0)
    chroma = np.hypot(lab[..., 1] - typical[1], lab[..., 2] - typical[2])
    skin &= (chroma < SKIN_CHROMA) & (
        lab[..., 0] > typical[0] - SKIN_DARK
    )  # a fringe or a lock of hair inside the outline is not skin and is not lifted
    if skin.sum() < 100:
        return picture
    lightness = np.where(
        skin, lab[..., 0], np.median(lab[..., 0][skin])
    )  # eyes, brows and lips are not skin and take no part
    window = max(3, int(feature * max(picture.shape[:2])))
    tone = gaussian_filter(grey_closing(lightness, size=(window, window)), window / 4.0)
    shortfall = np.clip(tone - lab[..., 0] - tolerance, 0.0, None)
    lift = np.minimum(strength * shortfall, limit) * gaussian_filter(skin.astype(np.float64), window / 5.0)
    out = lab.copy()
    out[..., 0] += np.where(skin, lift, 0.0)
    result = _rgb(out.reshape(-1, 3)).reshape(picture.shape)
    return np.clip(result, 0, 255).astype(np.uint8)
