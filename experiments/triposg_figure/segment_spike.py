"""Spike: MediaPipe's multiclass segmenter on the model-cut corpus fronts.  python segment_spike.py NAME [NAME ...]

Writes ``seg_sheet.png`` beside the model file: each photograph beside its classes (background, hair, body skin, face
skin, clothes, others).  Needs mediapipe, rembg and opencv in the interpreter, and the 256x256 multiclass model
(https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/).
Findings are in plans/FIGURE-TEXTURING.md, 'Segmentation spike'.
"""

import sys

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

D = './'  # holds selfie_multiclass_256x256.tflite and receives seg_sheet.png
C = '../clothes_reduce/corpus/'
seg = vision.ImageSegmenter.create_from_options(
    vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=D + 'selfie_multiclass_256x256.tflite'),
        output_category_mask=True,
    )
)
NAMES = ['background', 'hair', 'body-skin', 'face-skin', 'clothes', 'others']
PAL = np.array(
    [(255, 255, 255), (60, 60, 60), (240, 190, 150), (255, 120, 120), (60, 120, 220), (60, 200, 90)], np.uint8
)
tiles = []
for n in sys.argv[1:]:
    rgb = cv2.cvtColor(cv2.imread(C + n + '/work/triposg/front.png'), cv2.COLOR_BGR2RGB)
    # the figure's bounding box, from a rembg cut-out, so the segmenter sees the person and not the backdrop
    import rembg

    cut = np.asarray(rembg.remove(rgb, session=rembg.new_session('u2net_human_seg')))
    ys, xs = np.nonzero(cut[..., 3] > 127)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    crop = np.ascontiguousarray(rgb[y0 : y1 + 1, x0 : x1 + 1])
    res = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
    cat = np.squeeze(res.category_mask.numpy_view())
    lab = PAL[cat]
    both = np.hstack([crop, lab])
    scale = 520 / both.shape[0]
    tiles.append(cv2.resize(both, (int(both.shape[1] * scale), 520)))
    print(n, {NAMES[k]: int((cat == k).sum()) for k in range(6)})
cv2.imwrite(D + 'seg_sheet.png', cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
