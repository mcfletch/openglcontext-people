"""Quaternius' Universal Animation Library clips, retargeted onto the rig.

``grass-clumps/retarget.py`` carries a clip between two humanoid skeletons by
turning each bone to point where the source bone points. The library's clips
(``grass-clumps/ual/*_ual.glb``, on VRM bone names) are retargeted once onto
the rig of the default-shaped body. Every shape has the same bone rest
rotations (the identity), so those rotations play on any shape; only the hips
translation depends on the body, and ``clips.Clips`` scales it by the ratio of
hip heights.

This module needs the engine (``pip install openglcontext-people[engine]``): the retargeter reads
glTF through ``OpenGLContext.character``.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .clips import Clip, Clips
from .paths import write_atomic
from .rigging import Rig

__all__ = ['GRASS', 'SOURCE', 'load_or_retarget', 'retarget_clips']

#: The bones that turn by the source's turn from its own rest, not by where the source's bone points: the rig's
#: joints sit differently in the trunk from the library's (its spine joint is behind the pelvis, the library's in
#: front), and pointing the bones the same way turns the pelvis by the difference, so a standing figure leans.
TRUNK = ('hips', 'spine', 'chest', 'upperChest', 'neck', 'head')

GRASS = Path(__file__).resolve().parents[3] / 'grass-clumps'
SOURCE = GRASS / 'ual' / 'male_character_ual.glb'


def _retarget() -> Any:
    """The grass-clumps retarget module, found beside this workspace's other asset tools."""
    if str(GRASS) not in sys.path:
        sys.path.insert(0, str(GRASS))
    import retarget  # noqa: PLC0415 the path is set on the line above

    return retarget


def retarget_clips(rig: Rig, rest: np.ndarray, source: Path = SOURCE) -> Clips:
    """Retarget every clip of the library onto the rig whose rest translations are ``rest``."""
    module = _retarget()
    nodes: list[dict] = [
        {'name': name, 'translation': [float(v) for v in rest[i]], 'rotation': [0.0, 0.0, 0.0, 1.0]}
        for i, name in enumerate(rig.names)
    ]
    for bone, up in enumerate(rig.parent):
        if up >= 0:
            nodes[int(up)].setdefault('children', []).append(bone)
    document = module.Document(
        {'asset': {'version': '2.0'}, 'nodes': nodes, 'scenes': [{'nodes': [0]}], 'scene': 0}, b''
    )
    target = module.Skeleton(document)
    library = module.Document.read(str(source))
    mapping = module.Retarget(module.Skeleton(library), target, align='directions', hold_rest=TRUNK)
    hips = rig.names.index('hips')
    clips: dict[str, Clip] = {}
    for animation in library.gltf['animations']:
        channels = mapping.clip(library, animation)
        clip = Clip(animation.get('name', 'clip'), 0.0)
        for channel in channels:
            keys = (np.asarray(channel.times, dtype=float), np.asarray(channel.values, dtype=float))
            target_dict = clip.rotations if channel.path == 'rotation' else clip.translations
            target_dict[int(channel.node)] = keys
            clip.duration = max(clip.duration, float(channel.times.max()))
        clips[clip.name] = clip
    return Clips(clips, rest.copy(), float(np.sum(rest[: hips + 1, 1])))


def _pack(clips: Clips) -> dict[str, np.ndarray]:
    """Every array of ``clips`` under a flat name, with a JSON manifest of the clips' structure."""
    arrays: dict[str, np.ndarray] = {'rest': clips.rest}
    manifest = []
    for index, clip in enumerate(clips.clips.values()):
        for kind, keyed in (('rotations', clip.rotations), ('translations', clip.translations)):
            for bone, (times, values) in keyed.items():
                arrays['%d/%s/%d/times' % (index, kind, bone)] = times
                arrays['%d/%s/%d/values' % (index, kind, bone)] = values
        manifest.append(
            {
                'name': clip.name,
                'duration': clip.duration,
                'rotations': sorted(clip.rotations),
                'translations': sorted(clip.translations),
            }
        )
    meta = {'hips_height': clips.hips_height, 'clips': manifest}
    arrays['meta'] = np.frombuffer(json.dumps(meta).encode('utf-8'), dtype=np.uint8)
    return arrays


def _unpack(arrays: Any) -> Clips:
    meta = json.loads(bytes(arrays['meta']).decode('utf-8'))
    clips: dict[str, Clip] = {}
    for index, entry in enumerate(meta['clips']):
        clip = Clip(entry['name'], float(entry['duration']))
        for kind, keyed in (('rotations', clip.rotations), ('translations', clip.translations)):
            for bone in entry[kind]:
                keyed[bone] = (
                    arrays['%d/%s/%d/times' % (index, kind, bone)],
                    arrays['%d/%s/%d/values' % (index, kind, bone)],
                )
        clips[clip.name] = clip
    return Clips(clips, arrays['rest'], float(meta['hips_height']))


def load_or_retarget(rig: Rig, rest: np.ndarray, cache: Path) -> Clips:
    """The clips from a cache file, or retargeted and then cached.

    The cache is an ``.npz`` stamped with the source file's modification time and the rig's bone
    names; a file with another stamp is made again.
    """
    stamp = json.dumps([SOURCE.stat().st_mtime_ns, rig.names, 'directions', list(TRUNK)]).encode('utf-8')
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if bytes(saved['stamp']) == stamp:
                return _unpack({name: saved[name] for name in saved.files})
    clips = retarget_clips(rig, rest)
    buffer = io.BytesIO()
    arrays = {'stamp': np.frombuffer(stamp, dtype=np.uint8), **_pack(clips)}
    np.savez(buffer, allow_pickle=False, **arrays)
    write_atomic(cache, buffer.getvalue())
    return clips
