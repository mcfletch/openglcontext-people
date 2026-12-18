"""MediaPipe body and hand landmarks on the corpus front photographs: python pose_landmarks.py [NAME ...]

For ``corpus/NAME/work/triposg/front.png`` writes ``pose_landmarks.json``: ``pose``, 33 [x, y, z, visibility] points (x and y in pixels of the picture, z in
pixels too, relative to the hips), and ``hands``, a list of {``side``, ``points``} with 21 [x, y, z] points each, in pixels.  The picture is cut to the person's
bounding box for the hands, which are a few dozen pixels across in the whole picture; their pixels are mapped back.
Needs mediapipe, rembg, numpy and Pillow in the interpreter, and ``pose_landmarker_heavy.task`` and ``hand_landmarker.task`` in the working directory.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from PIL import Image

CORPUS = Path(__file__).resolve().parent.parent / 'clothes_reduce' / 'corpus'


def detect_pose(detector, picture: Image.Image) -> list[list[float]] | None:
    result = detector.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.asarray(picture)))
    )
    if not result.pose_landmarks:
        return None
    width, height = picture.size
    return [[p.x * width, p.y * height, p.z * width, p.visibility] for p in result.pose_landmarks[0]]


def detect_hands(detector, picture: Image.Image, box: tuple[int, int, int, int]) -> list[dict]:
    """Hand landmarks in the pixels of ``picture``, found in the crop ``box`` (left, top, right, bottom) scaled up."""
    left, top, right, bottom = box
    crop = picture.crop(box)
    factor = max(1.0, 1536.0 / max(crop.size))
    crop = crop.resize((int(crop.width * factor), int(crop.height * factor)), Image.LANCZOS)
    result = detector.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.asarray(crop)))
    )
    out = []
    for points, handed in zip(result.hand_landmarks, result.handedness, strict=True):
        out.append(
            {
                'side': handed[0].category_name,
                'score': float(handed[0].score),
                'points': [
                    [
                        left + p.x * crop.width / factor,
                        top + p.y * crop.height / factor,
                        p.z * crop.width / factor,
                    ]
                    for p in points
                ],
            }
        )
    return out


def main() -> None:
    names = sys.argv[1:] or sorted(
        p.name for p in CORPUS.iterdir() if (p / 'work' / 'triposg' / 'front.png').exists()
    )
    pose = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path='pose_landmarker_heavy.task'),
            running_mode=vision.RunningMode.IMAGE,
        )
    )
    hands = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.2,
            min_hand_presence_confidence=0.2,
        )
    )
    for name in names:
        work = CORPUS / name / 'work' / 'triposg'
        picture = Image.open(work / 'front.png').convert('RGB')
        found = detect_pose(pose, picture)
        out: dict = {'size': list(picture.size), 'pose': found, 'hands': []}
        if found:
            wrists = [found[i] for i in (15, 16)]
            reach = max(abs(found[11][0] - found[12][0]), 40.0)
            for k, wrist in enumerate(wrists):
                x, y = wrist[0], wrist[1]
                box = (
                    int(max(x - reach * 0.7, 0)),
                    int(max(y - reach * 0.7, 0)),
                    int(min(x + reach * 0.7, picture.width)),
                    int(min(y + reach * 0.7, picture.height)),
                )
                for hand in detect_hands(hands, picture, box):
                    hand['near_wrist'] = 15 + k
                    out['hands'].append(hand)
        staged = work / 'pose_landmarks.json.new'
        staged.write_text(json.dumps(out))
        os.replace(staged, work / 'pose_landmarks.json')
        print(
            name,
            'pose' if found else 'NO POSE',
            'hands',
            [(h['side'], h['near_wrist']) for h in out['hands']],
            flush=True,
        )


if __name__ == '__main__':
    main()
