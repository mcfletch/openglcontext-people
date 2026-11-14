import numpy as np
from more_views import sheet
from PIL import Image


def square(colour, size=1024):
    """A square picture of one colour with a white block where a person stands."""
    pix = np.full((size, size, 3), colour, np.uint8)
    pix[200:900, 412:612] = 255
    return Image.fromarray(pix)


def test_a_sheet_has_the_front_in_the_left_half_and_the_back_in_the_right():
    out = np.asarray(sheet(square(10), square(200)))
    assert out.shape == (832, 1216, 3)
    assert out[5, 5, 0] == 10 and out[5, 1210, 0] == 200


def test_the_person_stays_centred_in_each_half():
    out = np.asarray(sheet(square(10), square(10)))
    for half in (0, 608):
        columns = np.nonzero(out[400, half : half + 608, 0] == 255)[0]
        assert abs((columns.min() + columns.max()) / 2 - 304) < 3
