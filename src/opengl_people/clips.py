"""Retargeted animation clips as keyed rotations and translations, and sampling them for a body.

A ``Clip`` is keyed local rotations per bone and the hips' keyed translations. ``Clips`` holds
every clip of one library with the rest translations and hip height they were made for, and
samples them for any body: every shape has the same bone rest rotations (the identity), so the
rotations play on any shape, and the hips' travel is scaled by the ratio of hip heights.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ['Clip', 'Clips']


@dataclass
class Clip:
    """One retargeted clip: keyed local rotations per bone, and the hips' keyed translations."""

    name: str
    duration: float
    rotations: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    translations: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def sample(
        self, when: float, bones: int, in_place: bool = True, rest: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Local rotations (bones, 4) and translations (bones, 3) at ``when`` seconds, looping."""
        when = when % self.duration if self.duration > 0 else 0.0
        rotation = np.zeros((bones, 4))
        rotation[:, 3] = 1.0
        for bone, (times, keys) in self.rotations.items():
            rotation[bone] = _slerp(times, keys, when)
        translation = np.zeros((bones, 3)) if rest is None else rest.copy()
        for bone, (times, keys) in self.translations.items():
            value = np.array([np.interp(when, times, keys[:, axis]) for axis in range(3)])
            if in_place and rest is not None:
                value[[0, 2]] = rest[bone, [0, 2]]
            translation[bone] = value
        return rotation, translation


def _slerp(times: np.ndarray, keys: np.ndarray, when: float) -> np.ndarray:
    after = int(np.searchsorted(times, when))
    if after <= 0:
        return keys[0]
    if after >= len(times):
        return keys[-1]
    before = after - 1
    span = max(times[after] - times[before], 1e-9)
    fraction = (when - times[before]) / span
    a, b = keys[before], keys[after]
    cosine = float(a @ b)
    if cosine < 0.0:
        b, cosine = -b, -cosine
    if cosine > 0.9995:
        out = a + fraction * (b - a)
    else:
        angle = np.arccos(cosine)
        out = (np.sin((1 - fraction) * angle) * a + np.sin(fraction * angle) * b) / np.sin(angle)
    return out / np.linalg.norm(out)


@dataclass
class Clips:
    """Every retargeted clip, with the rest translations and hip height they were made for."""

    clips: dict[str, Clip]
    rest: np.ndarray
    hips_height: float

    def names(self) -> list[str]:
        return list(self.clips)

    def translation_track(
        self, name: str, bone: int, rest: np.ndarray, hips: int, in_place: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """The keys of one bone's translation for a body whose rest translations are ``rest``.

        The body's own rest plus the clip's travel from the rest it was retargeted to, scaled by
        the ratio of hip heights; with ``in_place`` the horizontal travel is dropped.
        """
        times, keys = self.clips[name].translations[bone]
        scale = float(np.sum(rest[: hips + 1, 1])) / self.hips_height if self.hips_height else 1.0
        travel = keys - self.rest[bone]
        if in_place:
            travel[:, [0, 2]] = 0.0
        return times, rest[bone] + travel * scale

    def sample(
        self, name: str, when: float, rest: np.ndarray, hips: int, in_place: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """The pose of ``name`` for a body whose rest translations are ``rest``.

        The hips' translation is the body's own rest plus the clip's travel, scaled by the
        ratio of hip heights.
        """
        clip = self.clips[name]
        rotation, translation = clip.sample(when, len(rest), in_place, self.rest)
        height = float(np.sum(rest[: hips + 1, 1]))
        scale = height / self.hips_height if self.hips_height else 1.0
        moved = np.flatnonzero(np.any(translation != self.rest, axis=1))
        for bone in moved:
            translation[bone] = rest[bone] + (translation[bone] - self.rest[bone]) * scale
        keep = np.setdiff1d(np.arange(len(rest)), moved)
        translation[keep] = rest[keep]
        return rotation, translation
