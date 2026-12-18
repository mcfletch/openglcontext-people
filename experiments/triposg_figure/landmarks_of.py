"""MediaPipe face landmarks of pictures: python landmarks_of.py OUT.json PICTURE [PICTURE ...]

Writes ``{picture: [[x, y, z] * 478] or null}`` in pixels, run in the interpreter that has MediaPipe, from ``image_fit_scan`` where ``face_landmarker.task`` is.
"""

from __future__ import annotations

import json
import os
import sys

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from PIL import Image

detector = vision.FaceLandmarker.create_from_options(
    vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path='face_landmarker.task'),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.2,
        min_face_presence_confidence=0.2,
    )
)
found: dict[str, list[list[float]] | None] = {}
for path in sys.argv[2:]:
    picture = Image.open(path).convert('RGB')
    result = detector.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.asarray(picture)))
    )
    found[path] = (
        [[p.x * picture.width, p.y * picture.height, p.z * picture.width] for p in result.face_landmarks[0]]
        if result.face_landmarks
        else None
    )
staged = sys.argv[1] + '.new'
with open(staged, 'w') as output:
    json.dump(found, output)
os.replace(staged, sys.argv[1])
