"""The bookkeeping of apply_bake that needs no window."""

import numpy as np
import pytest

apply_bake = pytest.importorskip('apply_bake', reason='needs an EGL context')


def views(*names):
    return (
        {n: np.zeros((4, 4, 3), np.uint8) for n in names},
        {n: np.ones((4, 4), bool) for n in names},
        {n: object() for n in names},
        {n: np.eye(3) for n in names},
    )


class TestMirroredViews:
    def test_the_missing_side_is_made_from_the_one_present(self):
        photos, masks, cameras, rotations = views('face_restore', 'face_right')
        mirrors = apply_bake.mirrored_views(photos, masks, cameras, rotations, 0.25)
        assert mirrors == {'face_left': 0.25}
        assert photos['face_left'] is photos['face_right']
        assert cameras['face_left'] is cameras['face_right']

    def test_both_sides_present_need_no_mirror(self):
        photos, masks, cameras, rotations = views('face_restore', 'face_left', 'face_right')
        assert apply_bake.mirrored_views(photos, masks, cameras, rotations, 0.0) == {}

    def test_without_a_restored_view_nothing_is_made(self):
        photos, masks, cameras, rotations = views('face_right')
        assert apply_bake.mirrored_views(photos, masks, cameras, rotations, 0.0) == {}
        assert 'face_left' not in photos

    def test_with_neither_side_nothing_is_made(self):
        photos, masks, cameras, rotations = views('face_restore')
        assert apply_bake.mirrored_views(photos, masks, cameras, rotations, 0.0) == {}
