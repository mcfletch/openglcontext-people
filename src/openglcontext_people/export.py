"""A figure as a skinned glTF 2.0 binary the engine loads as a ``CharacterModel``.

The skeleton is the rig's bones as nodes under ``root``, named as VRM humanoid
bones with identity rest rotations; each part (body, eyes, garments) is a mesh
skinned to it; the retargeted clips are animations on it. Textures are
embedded as PNG.
"""

from __future__ import annotations

import io
import json
import struct

import numpy as np
from PIL import Image

from .clips import Clips
from .figure import Figure, Part
from .materials import finish_of
from .rigging import Rig

FLOAT, UNSIGNED_SHORT, UNSIGNED_INT = 5126, 5123, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
WIDTH = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}

__all__ = ['export_glb', 'export_rigged_glb']


class _Builder:
    """Accumulates one binary buffer and the accessors into it."""

    def __init__(self) -> None:
        self.blob = bytearray()
        self.views: list[dict] = []
        self.accessors: list[dict] = []

    def view(self, data: bytes, target: int | None = None) -> int:
        self.blob += b'\0' * (-len(self.blob) % 4)
        entry = {'buffer': 0, 'byteOffset': len(self.blob), 'byteLength': len(data)}
        if target:
            entry['target'] = target
        self.blob += data
        self.views.append(entry)
        return len(self.views) - 1

    def accessor(
        self, array: np.ndarray, component: int, kind: str, target: int | None = None, bounds: bool = False
    ) -> int:
        dtype = {FLOAT: '<f4', UNSIGNED_SHORT: '<u2', UNSIGNED_INT: '<u4'}[component]
        data = np.ascontiguousarray(array, dtype=dtype).reshape(-1, WIDTH[kind])
        entry = {
            'bufferView': self.view(data.tobytes(), target),
            'componentType': component,
            'count': len(data),
            'type': kind,
        }
        if bounds:
            entry['min'] = [float(v) for v in data.min(axis=0)]
            entry['max'] = [float(v) for v in data.max(axis=0)]
        self.accessors.append(entry)
        return len(self.accessors) - 1


def _png(picture: Image.Image) -> bytes:
    out = io.BytesIO()
    picture.save(out, format='PNG')
    return out.getvalue()


def _skeleton_nodes(rig: Rig, rest: np.ndarray) -> list[dict]:
    """One glTF node per bone, named for it, translated by its rest offset from its parent, with its children listed."""
    nodes: list[dict] = [
        {'name': name, 'translation': [float(v) for v in rest[i]]} for i, name in enumerate(rig.names)
    ]
    for bone, up in enumerate(rig.parent):
        if up >= 0:
            nodes[int(up)].setdefault('children', []).append(bone)
    return nodes


def _inverse_binds(heads: np.ndarray) -> np.ndarray:
    """(bones, 16) inverse bind matrices, column-major, of bones with identity rest rotations at ``heads``."""
    inverse = np.tile(np.eye(4), (len(heads), 1, 1))
    inverse[:, 3, :3] = -heads  # column-major translation of the inverse bind
    return inverse.reshape(len(heads), 16)


def _animations(
    build: _Builder,
    library: Clips,
    rig: Rig,
    rest: np.ndarray,
    hips: int,
    names: list[str] | None,
    in_place: bool,
) -> list[dict]:
    """The clips ``names`` (all of the library's by default) as glTF animations on the skeleton's nodes."""
    animations: list[dict] = []
    for name in names if names is not None else library.names():
        clip = library.clips[name]
        samplers: list[dict] = []
        channels: list[dict] = []
        tracks = [(bone, 'rotation', times, keys) for bone, (times, keys) in clip.rotations.items()]
        for bone in clip.translations:
            times, keys = library.translation_track(name, bone, rest, hips, in_place)
            tracks.append((bone, 'translation', times, keys))
        for bone, path, times, keys in tracks:
            samplers.append(
                {
                    'input': build.accessor(times, FLOAT, 'SCALAR', bounds=True),
                    'output': build.accessor(keys, FLOAT, 'VEC4' if path == 'rotation' else 'VEC3'),
                    'interpolation': 'LINEAR',
                }
            )
            channels.append({'sampler': len(samplers) - 1, 'target': {'node': bone, 'path': path}})
        animations.append({'name': name, 'samplers': samplers, 'channels': channels})
    return animations


def _glb(gltf: dict, blob: bytes) -> bytes:
    """The glTF binary of the JSON ``gltf`` and the binary chunk ``blob``."""
    text = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
    text += b' ' * (-len(text) % 4)
    blob = bytes(blob) + b'\0' * (-len(blob) % 4)
    body = struct.pack('<II', len(text), 0x4E4F534A) + text + struct.pack('<II', len(blob), 0x004E4942) + blob
    return struct.pack('<4sII', b'glTF', 2, 12 + len(body)) + body


def export_glb(
    figure: Figure, skin: Image.Image | None, clips: list[str] | None = None, in_place: bool = True
) -> bytes:
    """The figure as a ``.glb``, in its rest pose, with ``clips`` (all of them by default)."""
    rig = figure.rig
    build = _Builder()
    count = len(rig.names)
    nodes = _skeleton_nodes(rig, figure.rest)
    skin_index = build.accessor(_inverse_binds(figure.heads), FLOAT, 'MAT4')
    credits = figure.credits()
    asset: dict = {'version': '2.0', 'generator': 'openglcontext_people'}
    if credits:
        asset['copyright'] = 'Clothing: ' + '; '.join(credits)
        asset['extras'] = {'credits': credits}
    gltf: dict = {
        'asset': asset,
        'skins': [{'joints': list(range(count)), 'inverseBindMatrices': skin_index, 'skeleton': 0}],
    }
    images: list[dict] = []
    textures: list[dict] = []
    materials: list[dict] = []
    meshes: list[dict] = []

    used: set[str] = set()

    def material_for(part: Part) -> int:
        picture = skin if part.garment.skin else part.garment.texture
        finish = finish_of(part.garment)
        spec: dict = {
            'name': part.name,
            'doubleSided': part.garment.transparent or part.garment.double_sided,
            'pbrMetallicRoughness': {
                'metallicFactor': finish.metallic,
                'roughnessFactor': 0.7 if part.garment.skin else finish.roughness,
            },
        }
        if finish.sheen is not None:
            spec['extensions'] = {
                'KHR_materials_specular': {'specularFactor': finish.specular},
                'KHR_materials_sheen': {
                    'sheenColorFactor': list(finish.sheen),
                    'sheenRoughnessFactor': finish.sheen_roughness,
                },
            }
            used.update(spec['extensions'])
        if picture is not None:
            images.append({'bufferView': build.view(_png(picture)), 'mimeType': 'image/png'})
            textures.append({'source': len(images) - 1})
            spec['pbrMetallicRoughness']['baseColorTexture'] = {'index': len(textures) - 1}
        elif not part.garment.skin:
            spec['pbrMetallicRoughness']['baseColorFactor'] = [*part.garment.colour, 1.0]
        if part.garment.normal is not None:
            images.append({'bufferView': build.view(_png(part.garment.normal)), 'mimeType': 'image/png'})
            textures.append({'source': len(images) - 1})
            spec['normalTexture'] = {'index': len(textures) - 1}
        if part.garment.transparent:
            spec['alphaMode'] = 'MASK'
            spec['alphaCutoff'] = 0.5
        materials.append(spec)
        return len(materials) - 1

    for part in figure.parts:
        flipped = part.mesh.texcoords * np.array([1.0, -1.0], np.float32) + np.array([0.0, 1.0], np.float32)
        attributes = {
            'POSITION': build.accessor(part.rest_positions, FLOAT, 'VEC3', ARRAY_BUFFER, bounds=True),
            'NORMAL': build.accessor(part.rest_normals, FLOAT, 'VEC3', ARRAY_BUFFER),
            'TEXCOORD_0': build.accessor(flipped, FLOAT, 'VEC2', ARRAY_BUFFER),
            'JOINTS_0': build.accessor(part.bones, UNSIGNED_SHORT, 'VEC4', ARRAY_BUFFER),
            'WEIGHTS_0': build.accessor(part.weights, FLOAT, 'VEC4', ARRAY_BUFFER),
        }
        indices = build.accessor(part.triangles.ravel(), UNSIGNED_INT, 'SCALAR', ELEMENT_ARRAY_BUFFER)
        meshes.append(
            {
                'name': part.name,
                'primitives': [
                    {'attributes': attributes, 'indices': indices, 'material': material_for(part)}
                ],
            }
        )
        nodes.append({'name': part.name, 'mesh': len(meshes) - 1, 'skin': 0})

    animations = _animations(build, figure.clips, rig, figure.rest, figure.hips, clips, in_place)

    gltf.update(
        {
            'scene': 0,
            **({'extensionsUsed': sorted(used)} if used else {}),
            'scenes': [{'nodes': [0] + list(range(count, len(nodes)))}],
            'nodes': nodes,
            'meshes': meshes,
            'materials': materials,
            'textures': textures,
            'images': images,
            'animations': animations,
            'accessors': build.accessors,
            'bufferViews': build.views,
            'buffers': [{'byteLength': len(build.blob)}],
        }
    )
    return _glb(gltf, bytes(build.blob))


def export_rigged_glb(
    rig: Rig,
    heads: np.ndarray,
    library: Clips,
    mesh: dict[str, np.ndarray],
    pictures: dict[str, Image.Image],
    name: str = 'figure',
    clips: list[str] | None = None,
    in_place: bool = True,
    parts: dict[str, dict[str, np.ndarray]] | None = None,
) -> bytes:
    """A skinned mesh on a rig's skeleton as a ``.glb`` the engine loads as a ``CharacterModel``, with the retargeted clips.

    ``heads`` are the (bones, 3) joint positions of the skeleton in its rest pose, which has identity rotations at every bone as ``Rig`` has; ``library`` is
    the ``Clips`` to attach (all of them by default).  ``mesh`` has ``positions``, ``normals``, ``uv`` (already in glTF's convention, v down), ``triangles``, ``joints`` and ``weights`` (V, 4);
    ``pictures`` has ``base_color``, and optionally ``metallic_roughness`` and ``normal``, each a PIL image.  The material is metallic 1 and roughness 1 where
    ``metallic_roughness`` is given, so the picture's values are the ones used.  ``parts`` are further meshes of the same figure, named: each is a node of its own
    (``<name>_<part>``, with ``extras = {'role': part}``) skinned to the same skeleton and sharing the material, so an application can hide the body under the
    clothes, or take a skirt out to simulate it, without touching the rest.
    """
    build = _Builder()
    count = len(rig.names)
    rest = rig.rest_translations(heads)
    nodes = _skeleton_nodes(rig, rest)
    skin_index = build.accessor(_inverse_binds(heads), FLOAT, 'MAT4')
    images: list[dict] = []
    textures: list[dict] = []

    def texture(picture: Image.Image) -> dict:
        images.append({'bufferView': build.view(_png(picture)), 'mimeType': 'image/png'})
        textures.append({'source': len(images) - 1})
        return {'index': len(textures) - 1}

    material: dict = {
        'name': name,
        'pbrMetallicRoughness': {
            'baseColorTexture': texture(pictures['base_color']),
            'metallicFactor': 0.0,
            'roughnessFactor': 0.8,
        },
    }
    if 'metallic_roughness' in pictures:
        material['pbrMetallicRoughness'].update(
            {
                'metallicRoughnessTexture': texture(pictures['metallic_roughness']),
                'metallicFactor': 1.0,
                'roughnessFactor': 1.0,
            }
        )
    if 'normal' in pictures:
        material['normalTexture'] = texture(pictures['normal'])

    def primitive(part: dict[str, np.ndarray]) -> dict:
        attributes = {
            'POSITION': build.accessor(part['positions'], FLOAT, 'VEC3', ARRAY_BUFFER, bounds=True),
            'NORMAL': build.accessor(part['normals'], FLOAT, 'VEC3', ARRAY_BUFFER),
            'TEXCOORD_0': build.accessor(part['uv'], FLOAT, 'VEC2', ARRAY_BUFFER),
            'JOINTS_0': build.accessor(part['joints'], UNSIGNED_SHORT, 'VEC4', ARRAY_BUFFER),
            'WEIGHTS_0': build.accessor(part['weights'], FLOAT, 'VEC4', ARRAY_BUFFER),
        }
        indices = build.accessor(
            np.asarray(part['triangles']).ravel(), UNSIGNED_INT, 'SCALAR', ELEMENT_ARRAY_BUFFER
        )
        return {'attributes': attributes, 'indices': indices, 'material': 0}

    meshes = [{'name': name, 'primitives': [primitive(mesh)]}]
    nodes.append({'name': name, 'mesh': 0, 'skin': 0})
    for part, part_mesh in (parts or {}).items():
        meshes.append({'name': f'{name}_{part}', 'primitives': [primitive(part_mesh)]})
        nodes.append({'name': f'{name}_{part}', 'mesh': len(meshes) - 1, 'skin': 0, 'extras': {'role': part}})
    gltf = {
        'asset': {'version': '2.0', 'generator': 'openglcontext_people'},
        'scene': 0,
        'scenes': [{'nodes': [0, *range(count, len(nodes))]}],
        'nodes': nodes,
        'skins': [{'joints': list(range(count)), 'inverseBindMatrices': skin_index, 'skeleton': 0}],
        'meshes': meshes,
        'materials': [material],
        'textures': textures,
        'images': images,
        'animations': _animations(build, library, rig, rest, rig.names.index('hips'), clips, in_place),
        'accessors': build.accessors,
        'bufferViews': build.views,
        'buffers': [{'byteLength': len(build.blob)}],
    }
    return _glb(gltf, bytes(build.blob))
