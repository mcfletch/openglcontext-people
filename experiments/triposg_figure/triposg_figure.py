"""A game-budget figure mesh from a TripoSG geometry GLB.

    python triposg_figure.py IN.glb OUT.glb [--faces 25000]

IN is the welded surface the flux-server ``/v1/3d/geometry`` endpoint answers (several hundred thousand
faces).  OUT is the same figure without the ground sheet and the hidden surfaces, reduced to ``--faces``
triangles with the head and the ends of limbs given most of them.
"""

from __future__ import annotations

import argparse
import time

import cleanup
import numpy as np
import trimesh
from opengl_decimate import SimplifyOptions, simplify

WORKING = 150_000  # faces the cleanup runs on: the model's own grid is finer than any cull needs


def reduce_to(
    positions: np.ndarray, faces: np.ndarray, target: int, **options
) -> tuple[np.ndarray, np.ndarray]:
    """``positions`` and ``faces`` reduced to ``target`` triangles by ``opengl_decimate``."""
    result = simplify(
        {'POSITION': positions.astype(np.float32)},
        faces.astype(np.uint32).reshape(-1),
        SimplifyOptions(target_count=target, **options),
    )
    return result.attributes['POSITION'].astype(float), result.indices.reshape(-1, 3).astype(int)


def figure_mesh(positions: np.ndarray, faces: np.ndarray, target: int = 25_000, piece: float = 0.01):
    """The figure of ``positions`` and ``faces`` at ``target`` triangles, and its per-vertex normals.

    Pieces holding under ``piece`` of the faces are dropped after the cull (the specks of the grid).
    """
    if len(faces) > WORKING:
        positions, faces = reduce_to(positions, faces, WORKING)
    positions, faces = cleanup.remove_ground(positions, faces)
    seen = cleanup.visible_faces(positions, faces, protect=cleanup.protected(positions, faces))
    positions, faces = cleanup.compact(positions, faces[seen])
    positions, faces = cleanup.zip_gaps(positions, faces)
    positions, faces = cleanup.trim_hem(positions, faces)
    parts = trimesh.Trimesh(positions, faces, process=False).split(only_watertight=False)
    kept = [p for p in parts if len(p.faces) >= piece * len(faces)]
    whole = trimesh.util.concatenate(kept)
    positions, faces = np.asarray(whole.vertices, float), np.asarray(whole.faces)
    result = simplify(
        {'POSITION': positions.astype(np.float32)},
        faces.astype(np.uint32).reshape(-1),
        SimplifyOptions(
            target_count=target,
            vertex_weight=cleanup.importance(positions, faces),
            boundary_weight=3.0,
            recompute_normals=True,
        ),
    )
    return result.attributes['POSITION'], result.indices.reshape(-1, 3), result.attributes['NORMAL']


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('source')
    parser.add_argument('destination')
    parser.add_argument('--faces', type=int, default=25_000)
    arguments = parser.parse_args()
    started = time.time()
    mesh = trimesh.load(arguments.source, force='mesh', process=False)
    positions, faces, normals = figure_mesh(
        np.asarray(mesh.vertices, float), np.asarray(mesh.faces), arguments.faces
    )
    trimesh.Trimesh(positions, faces, vertex_normals=normals, process=False).export(arguments.destination)
    print(f'{len(mesh.faces)} -> {len(faces)} faces in {time.time() - started:.1f} s')


if __name__ == '__main__':
    main()
