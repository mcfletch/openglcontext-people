"""The exported figure, through the engine's own character machinery."""

import numpy as np

from openglcontext_people.export import export_glb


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


def test_the_engine_loads_a_rigged_mesh_and_plays_a_clip_on_it(shaper, rig, clips):
    from OpenGLContext.character.model import CharacterModel
    from PIL import Image

    from openglcontext_people.bodyshape import Macros
    from openglcontext_people.export import export_rigged_glb

    heads = rig.heads(shaper.shape(Macros()))
    hips, upper_arm = rig.names.index('hips'), rig.names.index('leftUpperArm')
    positions = np.array(
        [
            [0.0, 0.9, 0.0],
            [0.1, 0.9, 0.0],
            [0.0, 1.0, 0.0],
            [0.2, 1.3, 0.0],
            [0.3, 1.3, 0.0],
            [0.2, 1.2, 0.0],
        ],
        np.float32,
    )
    mesh = {
        'positions': positions,
        'normals': np.tile([0.0, 0.0, 1.0], (6, 1)).astype(np.float32),
        'uv': np.array([[0.1, 0.1], [0.2, 0.1], [0.1, 0.2]] * 2, np.float32),
        'triangles': np.array([[0, 1, 2], [3, 4, 5]]),
        'joints': np.array([[hips, 0, 0, 0]] * 3 + [[upper_arm, 0, 0, 0]] * 3),
        'weights': np.array([[1.0, 0.0, 0.0, 0.0]] * 6, np.float32),
    }
    pictures = {
        name: Image.new('RGB', (8, 8), (200, 150, 120))
        for name in ('base_color', 'metallic_roughness', 'normal')
    }
    model = CharacterModel.load(export_rigged_glb(rig, heads, clips, mesh, pictures, name='test'))
    assert model.humanoid is not None
    assert len(model.clips) == 43 and 'Walk_Loop' in model.clips
    assert len(meshes_of(model)) == 1
    model.play('Walk_Loop')
    model.update(0.37)
    moved = meshes_of(model)[0]
    assert moved.positions is not None


def test_a_clip_subset_can_be_exported_with_a_rigged_mesh(shaper, rig, clips):
    from PIL import Image

    from openglcontext_people.bodyshape import Macros
    from openglcontext_people.export import export_rigged_glb

    heads = rig.heads(shaper.shape(Macros()))
    mesh = {
        'positions': np.zeros((3, 3), np.float32),
        'normals': np.tile([0.0, 0.0, 1.0], (3, 1)).astype(np.float32),
        'uv': np.zeros((3, 2), np.float32),
        'triangles': np.array([[0, 1, 2]]),
        'joints': np.zeros((3, 4), int),
        'weights': np.array([[1.0, 0, 0, 0]] * 3, np.float32),
    }
    data = export_rigged_glb(
        rig, heads, clips, mesh, {'base_color': Image.new('RGB', (4, 4))}, clips=['Walk_Loop']
    )
    assert data[:4] == b'glTF'
    assert b'Walk_Loop' in data and b'Idle_Loop' not in data


def test_a_rigged_export_poses_the_same_in_a_crowd_as_alone(shaper, rig, clips):
    import numpy as np
    from OpenGLContext.character.crowd import Crowd
    from OpenGLContext.character.model import CharacterModel
    from OpenGLContext.loaders.gltf import load_gltf, parse_gltf
    from PIL import Image

    from openglcontext_people.bodyshape import Macros
    from openglcontext_people.export import export_rigged_glb

    heads = rig.heads(shaper.shape(Macros()))
    hips = rig.names.index('hips')
    mesh = {
        'positions': np.array([[0.0, 0.9, 0.0], [0.1, 0.9, 0.0], [0.0, 1.0, 0.0]], np.float32),
        'normals': np.tile([0.0, 0.0, 1.0], (3, 1)).astype(np.float32),
        'uv': np.zeros((3, 2), np.float32),
        'triangles': np.array([[0, 1, 2]]),
        'joints': np.array([[hips, 0, 0, 0]] * 3),
        'weights': np.array([[1.0, 0.0, 0.0, 0.0]] * 3, np.float32),
    }
    document = parse_gltf(
        export_rigged_glb(
            rig, heads, clips, mesh, {'base_color': Image.new('RGB', (4, 4))}, clips=['Walk_Loop']
        )
    )

    def figure():
        model = CharacterModel(load_gltf(document=document))
        model.mixer.pose_write = 'exposed'
        model.play('Walk_Loop')
        return model

    alone, together = figure(), figure()
    crowd = Crowd()
    crowd.add(together)
    for _ in range(5):
        alone.update(1 / 30)
        crowd.update(1 / 30)
    turned = lambda model: np.asarray([list(t.rotation) for t in model.mixer.rig.transforms])  # noqa: E731 a short reader of the pose
    assert np.allclose(turned(alone), turned(together), atol=1e-9)


def test_parts_are_separate_nodes_on_the_same_skeleton_that_can_be_told_apart(shaper, rig, clips):
    from OpenGLContext.character.model import CharacterModel
    from PIL import Image

    from openglcontext_people.bodyshape import Macros
    from openglcontext_people.export import export_rigged_glb

    heads = rig.heads(shaper.shape(Macros()))
    hips = rig.names.index('hips')

    def triangle(shift):
        return {
            'positions': np.array(
                [[0.0 + shift, 0.9, 0.0], [0.1 + shift, 0.9, 0.0], [0.0 + shift, 1.0, 0.0]], np.float32
            ),
            'normals': np.tile([0.0, 0.0, 1.0], (3, 1)).astype(np.float32),
            'uv': np.zeros((3, 2), np.float32),
            'triangles': np.array([[0, 1, 2]]),
            'joints': np.array([[hips, 0, 0, 0]] * 3),
            'weights': np.array([[1.0, 0.0, 0.0, 0.0]] * 3, np.float32),
        }

    data = export_rigged_glb(
        rig,
        heads,
        clips,
        triangle(0.0),
        {'base_color': Image.new('RGB', (4, 4))},
        parts={'underbody': triangle(1.0)},
        clips=['Walk_Loop'],
    )
    model = CharacterModel.load(data)
    assert len(meshes_of(model)) == 2
    assert b'"role":"underbody"' in data and b'_underbody' in data
