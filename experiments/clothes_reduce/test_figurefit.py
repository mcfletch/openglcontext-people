"""Tests for ``figurefit``: the arms of a garment with no sleeves."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'image_fit_scan'))
import figurefit
from test_sleeves import box


def test_a_garment_with_no_sleeves_keeps_its_arms_near_a_hanging_pose():
    P, T = box(half=0.15, tall=0.4, deep=0.1); P = P * 1.0
    fit = figurefit.Fit(P, T, figurefit.Settings())
    assert fit.aim_arms() == []
    for bone in ('leftUpperArm', 'rightUpperArm'):
        k = figurefit.LIMBS.index(bone); lo, hi = figurefit.POSE + 3 * k, figurefit.POSE + 3 * k + 3
        assert (fit.hi[lo:hi] - fit.lo[lo:hi] <= 2 * figurefit.HANG + 1e-9).all()


def test_an_arm_aimed_along_its_sleeve_is_bounded_around_the_aim():
    from test_sleeves import torso_with_sleeves
    P, T, _ = torso_with_sleeves(); fit = figurefit.Fit(P, T, figurefit.Settings())
    assert fit.aim_arms() == ['left', 'right']
    for bone in ('leftUpperArm', 'leftLowerArm', 'rightUpperArm', 'rightLowerArm'):
        k = figurefit.LIMBS.index(bone); lo, hi = figurefit.POSE + 3 * k, figurefit.POSE + 3 * k + 3
        assert (fit.hi[lo:hi] - fit.lo[lo:hi] <= 2 * figurefit.HANG + 1e-9).all()
