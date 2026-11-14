"""Tests for ``photo``: the foreground of a studio photograph."""

import numpy as np

import photo


def studio(height=240, width=160):
    """A backdrop that darkens toward the edges, a dark figure, a pale garment close to the backdrop's colour in the middle, and a floor shadow."""
    y, x = np.mgrid[0:height, 0:width]
    falloff = 1.0 - 0.25 * (((x - width / 2) / (width / 2)) ** 2 + ((y - height / 2) / (height / 2)) ** 2)
    pix = np.stack([200 * falloff, 202 * falloff, 208 * falloff], -1).astype(np.float32)
    figure = np.zeros((height, width), bool)
    figure[40:80, 70:90] = True  # a dark head and shoulders
    garment = np.zeros((height, width), bool)
    garment[80:170, 55:105] = True  # pale, a few levels from the backdrop
    shadow = np.zeros((height, width), bool)
    shadow[185:200, 40:120] = True
    pix[shadow] *= 0.8
    pix[garment] = pix[garment] * 0.5 + np.array([226, 214, 190]) * 0.5 * falloff[garment][:, None]
    pix[figure] = [60, 40, 35]
    return pix, figure, garment, shadow


def test_a_pale_garment_is_found_and_a_floor_shadow_is_not():
    pix, figure, garment, shadow = studio()
    found = photo.foreground(pix, count=1, smallest=200) > 0
    assert found[figure].mean() > 0.95 and found[garment].mean() > 0.9
    assert found[shadow].mean() < 0.05


def test_a_hole_in_the_garment_is_filled():
    pix, figure, garment, _ = studio()
    pix[110:120, 70:85] = [205, 207, 212] * np.ones((10, 15, 1)) * 0.98
    assert (photo.foreground(pix, count=1, smallest=200) > 0)[110:120, 70:85].all()
