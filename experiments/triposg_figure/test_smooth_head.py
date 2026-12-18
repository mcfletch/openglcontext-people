"""Smoothing the hair of a grafted head, on a ball of noisy hair over a smooth face."""

from __future__ import annotations

import json

import numpy as np
import smooth_head
import trimesh


def setup(tmp_path, monkeypatch):
    ball = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    positions = np.asarray(ball.vertices).copy()
    faces = np.asarray(ball.faces)
    rng = np.random.default_rng(4)
    positions *= (1.0 + rng.normal(0, 0.05, len(positions)))[:, None]
    work = tmp_path / 'figure' / 'work' / 'triposg'
    work.mkdir(parents=True)
    trimesh.Trimesh(positions, faces, process=False).export(work / 'figure_head.glb')
    centre = positions[faces].mean(axis=1)
    np.save(
        work / 'face_labels_head.npy', np.where(centre[:, 2] > 0.0, 11, 2).astype(np.uint8)
    )  # the front is face, the back hair
    (work / 'graft.json').write_text(json.dumps({'plane': -0.5}))
    monkeypatch.setattr(smooth_head, 'CORPUS', tmp_path)
    return work, positions, faces


class TestSmoothFigure:
    def test_the_hair_is_smoothed_and_the_face_is_not(self, tmp_path, monkeypatch):
        work, positions, faces = setup(tmp_path, monkeypatch)
        moved = smooth_head.smooth_figure('figure')
        after = np.asarray(trimesh.load(work / 'figure_head.glb', force='mesh', process=False).vertices)
        hair = np.zeros(len(positions), bool)
        hair[np.unique(faces[np.load(work / 'face_labels_head.npy') == smooth_head.HAIR])] = True
        face_only = ~hair
        assert moved > 0
        assert (
            np.linalg.norm(after[hair & (positions[:, 1] > -0.5)], axis=1).std()
            < 0.5 * np.linalg.norm(positions[hair & (positions[:, 1] > -0.5)], axis=1).std()
        )
        assert np.allclose(after[face_only], positions[face_only], atol=1e-4)  # glb stores float32

    def test_a_figure_without_a_grafted_head_is_left_alone(self, tmp_path, monkeypatch):
        monkeypatch.setattr(smooth_head, 'CORPUS', tmp_path)
        (tmp_path / 'figure' / 'work' / 'triposg').mkdir(parents=True)
        assert smooth_head.smooth_figure('figure') == 0
