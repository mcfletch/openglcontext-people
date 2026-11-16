"""Garment and body-part labels for the corpus pictures: python segformer_labels.py [--view front|side|back] [NAME ...]

For each character writes ``corpus/NAME/work/triposg/labels_front.png`` (``labels_side.png`` for ``--view side``), a mode-L picture the size of ``front.png`` whose pixel
values are the class numbers of ``mattmdjaga/segformer_b2_clothes`` (``CLASSES``; 0 is background).  The photograph is cut
out by a rembg model first and the segmenter sees the person's bounding box, so it is not given the backdrop.

Needs torch, transformers, rembg, numpy and Pillow in the interpreter.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rembg
import torch
from PIL import Image
from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor

CORPUS = Path(__file__).resolve().parent.parent / 'clothes_reduce' / 'corpus'
MODEL = 'mattmdjaga/segformer_b2_clothes'
CLASSES = [
    'background', 'hat', 'hair', 'sunglasses', 'upper-clothes', 'skirt', 'pants', 'dress', 'belt',
    'left-shoe', 'right-shoe', 'face', 'left-leg', 'right-leg', 'left-arm', 'right-arm', 'bag', 'scarf',
]  # fmt: skip


def person_box(photo: Image.Image) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the person in ``photo``, from a rembg cut-out."""
    cut = np.asarray(rembg.remove(photo, session=rembg.new_session('u2net_human_seg')))
    rows, columns = np.nonzero(cut[..., 3] > 127)
    return int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1


def label_photo(photo: Image.Image, processor, model) -> np.ndarray:
    """A uint8 class map the size of ``photo``: ``CLASSES`` inside the person's bounding box, 0 outside it."""
    left, top, right, bottom = person_box(photo)
    crop = photo.crop((left, top, right, bottom))
    with torch.no_grad():
        logits = model(**processor(images=crop, return_tensors='pt')).logits
    up = torch.nn.functional.interpolate(
        logits, size=(bottom - top, right - left), mode='bilinear', align_corners=False
    )
    labels = np.zeros((photo.height, photo.width), np.uint8)
    labels[top:bottom, left:right] = up.argmax(1)[0].numpy()
    return labels


def main() -> None:
    arguments = sys.argv[1:]
    view = 'front'
    if '--view' in arguments:
        at = arguments.index('--view')
        view = arguments[at + 1]
        del arguments[at : at + 2]
    names = arguments or sorted(
        p.name for p in CORPUS.iterdir() if (p / 'work' / 'triposg' / f'{view}.png').exists()
    )
    processor = SegformerImageProcessor.from_pretrained(MODEL)
    model = AutoModelForSemanticSegmentation.from_pretrained(MODEL).eval()
    assert [model.config.id2label[i].lower() for i in range(len(CLASSES))] == CLASSES
    for name in names:
        work = CORPUS / name / 'work' / 'triposg'
        photo = Image.open(work / f'{view}.png').convert('RGB')
        labels = label_photo(photo, processor, model)
        Image.fromarray(labels, 'L').save(work / f'labels_{view}.png')
        print(name, {CLASSES[k]: int((labels == k).sum()) for k in np.unique(labels) if k})


if __name__ == '__main__':
    main()
