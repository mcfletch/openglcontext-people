"""The exported figure, through the engine's own character machinery."""

import numpy as np

from opengl_people.export import export_glb


def load(figure):
    from OpenGLContext.character.model import CharacterModel

    return CharacterModel.load(export_glb(figure, None))


def meshes_of(model):
    found = []

    def walk(node):
        geometry = getattr(node, 'geometry', None)
        if geometry is not None and getattr(geometry, 'positions', None) is not None:
            found.append(geometry)
        for child in getattr(node, 'children', None) or []:
            walk(child)

    walk(model.group)
    return found


def test_the_engine_loads_a_figure_as_a_humanoid_with_every_clip(figure):
    model = load(figure)
    assert model.humanoid is not None
    assert len(model.clips) == 43 and 'Walk_Loop' in model.clips
    assert len(meshes_of(model)) == len(figure.parts)


def test_the_engines_skinning_agrees_with_the_editors_at_a_moment_in_a_clip(figure):
    model = load(figure)
    model.play('Walk_Loop')
    model.update(0.37)
    ours = {part.name: positions for part, positions, _ in figure.posed('Walk_Loop', 0.37)}
    for mesh, part in zip(meshes_of(model), figure.parts):
        theirs = np.asarray(mesh.posed_positions())
        assert theirs.shape == ours[part.name].shape
        assert np.abs(theirs - ours[part.name]).max() < 1e-4, part.name


def test_the_exported_rest_pose_is_the_shaped_body(figure):
    model = load(figure)
    body = meshes_of(model)[0]
    assert np.abs(np.asarray(body.positions) - figure.parts[0].rest_positions).max() < 1e-5


def test_an_apron_is_exported_double_sided_and_the_body_is_not(figure):
    import json
    import struct

    figure.dress({'over': 'apron_waist_linen_undyed'})
    data = export_glb(figure, None)
    length = struct.unpack_from('<I', data, 12)[0]
    document = json.loads(data[20 : 20 + length])
    sided = {material['name']: material['doubleSided'] for material in document['materials']}
    assert sided['apron-waist'] is True
    assert sided['body'] is False


def test_a_garments_normal_picture_is_exported_as_the_materials_normal_texture(figure):
    import json
    import struct
    from dataclasses import replace

    from PIL import Image

    figure.dress({'over': 'apron_waist_linen_undyed'})
    apron = next(part for part in figure.parts if part.name == 'apron-waist')
    apron.garment = replace(apron.garment, normal=Image.new('RGB', (8, 8), (128, 128, 255)))
    data = export_glb(figure, None)
    length = struct.unpack_from('<I', data, 12)[0]
    document = json.loads(data[20 : 20 + length])
    materials = {material['name']: material for material in document['materials']}
    normal = materials['apron-waist']['normalTexture']['index']
    assert document['images'][document['textures'][normal]['source']]['mimeType'] == 'image/png'
    assert 'normalTexture' not in materials['body']
