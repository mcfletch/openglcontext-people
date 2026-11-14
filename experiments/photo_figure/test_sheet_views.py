import numpy as np
import photo_figure
from PIL import Image


def person_on_grey(width, height, left, right):
    """A grey picture with a dark figure between columns ``left`` and ``right``."""
    pix = np.full((height, width, 3), 140, np.uint8)
    pix[100 : height - 60, left:right] = (60, 40, 30)
    return Image.fromarray(pix)


def test_a_picture_named_person_side_beside_the_sheet_is_the_side_view(tmp_path):
    sheet = np.full((832, 1216, 3), 140, np.uint8)
    sheet[100:770, 250:350] = (60, 40, 30)
    sheet[100:770, 858:958] = (60, 40, 30)
    Image.fromarray(sheet).save(tmp_path / 'person.png')
    person_on_grey(832, 832, 380, 450).save(tmp_path / 'person-side.png')
    masks, photos, height = photo_figure.sheet_views(str(tmp_path / 'person.png'))
    assert set(masks) == {'front', 'back', 'side'} == set(photos)
    assert height == 832 and masks['side'].shape == (832, 832)
    assert masks['side'][400, 415] and not masks['side'][400, 100]


def test_a_sheet_alone_has_a_front_and_a_back(tmp_path):
    sheet = np.full((832, 1216, 3), 140, np.uint8)
    sheet[100:770, 250:350] = (60, 40, 30)
    sheet[100:770, 858:958] = (60, 40, 30)
    Image.fromarray(sheet).save(tmp_path / 'person.png')
    masks, _, _ = photo_figure.sheet_views(str(tmp_path / 'person.png'))
    assert set(masks) == {'front', 'back'}
