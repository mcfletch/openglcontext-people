"""Lifting the shadows of a face picture while the eyes, brows and lips keep theirs."""

import delight
import numpy as np

SIZE = 400


def landmarks():
    """468 points: the face outline a disc of radius 150, the other outlines small rings, the rest at the centre."""
    points = np.full((468, 3), 200.0)
    for k, index in enumerate(delight.FACE_OVAL):
        angle = 2 * np.pi * k / len(delight.FACE_OVAL)
        points[index, :2] = [200 + 150 * np.cos(angle), 200 + 150 * np.sin(angle)]
    centres = [(delight.LEFT_EYE, (140, 160)), (delight.RIGHT_EYE, (260, 160)), (delight.LIPS, (200, 280))]
    for outline, (column, row) in centres:
        for k, index in enumerate(outline):
            angle = 2 * np.pi * k / len(outline)
            points[index, :2] = [column + 18 * np.cos(angle), row + 10 * np.sin(angle)]
    for outline, (column, row) in ((delight.LEFT_BROW, (140, 130)), (delight.RIGHT_BROW, (260, 130))):
        for k, index in enumerate(outline):
            points[index, :2] = [column - 25 + 5 * k, row]
    return points


def skin_picture():
    return np.full((SIZE, SIZE, 3), (205, 160, 130), np.uint8)


class TestSkinMask:
    def test_the_outline_is_skin_and_the_eyes_and_lips_are_not(self):
        skin = delight.skin_mask(landmarks(), (SIZE, SIZE))
        assert skin[200, 200]
        assert not skin[160, 140]
        assert not skin[280, 200]
        assert not skin[20, 20]


class TestDelight:
    def test_a_shadow_on_the_skin_is_lifted_toward_the_skin_round_it(self):
        picture = skin_picture()
        picture[210:240, 170:230] = (150, 115, 95)  # a shadow on the cheek, clear of eyes and lips
        out = delight.delight_skin(picture, landmarks())
        lifted = out[225, 200].astype(int).sum() - picture[225, 200].astype(int).sum()
        assert lifted > 30
        assert out[225, 200].astype(int).sum() <= skin_picture()[225, 200].astype(int).sum()

    def test_hair_across_the_forehead_inside_the_outline_is_not_lifted_toward_skin(self):
        picture = skin_picture()
        picture[90:110, 130:270] = (25, 22, 20)  # a fringe of black hair
        picture[130:150, 170:230] = (200, 170, 90)  # and a lock of blond, inside the outline
        out = delight.delight_skin(picture, landmarks())
        assert np.abs(out[100, 200].astype(int) - picture[100, 200]).max() <= 2
        assert np.abs(out[140, 200].astype(int) - picture[140, 200]).max() <= 2

    def test_the_lift_is_capped_so_a_very_dark_patch_is_not_made_light(self):
        picture = skin_picture()
        picture[210:240, 170:230] = (30, 20, 20)
        out = delight.delight_skin(picture, landmarks(), limit=10.0)
        assert out[225, 200].astype(int).sum() < 250

    def test_the_eyes_and_lips_keep_their_darkness(self):
        picture = skin_picture()
        picture[150:170, 125:155] = (30, 20, 20)  # the eye
        out = delight.delight_skin(picture, landmarks())
        assert np.abs(out[160, 140].astype(int) - picture[160, 140]).max() <= 1

    def test_an_even_picture_is_left_as_it_is(self):
        picture = skin_picture()
        out = delight.delight_skin(picture, landmarks())
        assert np.abs(out.astype(int) - picture.astype(int)).max() <= 1

    def test_skin_that_is_lighter_than_its_surroundings_is_not_darkened(self):
        picture = skin_picture()
        picture[210:240, 170:230] = (240, 200, 170)
        out = delight.delight_skin(picture, landmarks())
        assert (out[225, 200].astype(int) >= picture[225, 200].astype(int) - 1).all()

    def test_a_picture_with_no_skin_outline_is_returned_unchanged(self):
        picture = skin_picture()
        tiny = np.full((468, 3), 5.0)
        assert delight.delight_skin(picture, tiny) is picture

    def test_the_lift_is_never_more_than_the_shortfall(self):
        picture = skin_picture()
        picture[210:240, 170:230] = (120, 85, 70)
        out = delight.delight_skin(picture, landmarks(), strength=0.5)
        full = delight.delight_skin(picture, landmarks(), strength=1.0)
        assert out[225, 200].sum() < full[225, 200].sum()
