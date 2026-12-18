"""The box-projection atlas: whole sheets, faces in the order they came, no two faces of a sheet on the same texels."""

import atlas_bake as bake
import numpy as np
import pytest
import sheets
import trimesh

SIZE = 512


def ball():
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.6)
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def planes():
    """Two parallel squares facing +z, a tenth of a unit apart, the nearer covering the farther from the front."""
    axis = np.linspace(-0.5, 0.5, 7)
    grid_x, grid_y = np.meshgrid(axis, axis)
    base = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.zeros(49)])
    corner = np.arange(49).reshape(7, 7)
    lower, upper = corner[:-1, :-1].ravel(), corner[1:, 1:].ravel()
    one = np.vstack([np.column_stack([lower, lower + 1, upper]), np.column_stack([lower, upper, upper - 1])])
    one = one[:, ::-1]  # counter-clockwise seen from +z
    return np.vstack([base, base + [0.0, 0.0, 0.1]]), np.vstack([one, one + 49])


def owners(uv, faces):
    found, _ = bake.rasterise(uv, faces, SIZE)
    return len(np.unique(found[found >= 0])) / len(faces)


def uv_area(uv, faces):
    a, b, c = (uv[faces[:, k]] for k in range(3))
    return np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])) / 2.0


class TestUnwrapSheets:
    def test_the_faces_keep_their_order_and_their_corners(self):
        positions, faces = ball()
        new_positions, new_faces, uv = sheets.unwrap_sheets(positions, faces, resolution=SIZE)
        assert np.allclose(new_positions[new_faces], positions[faces])
        assert uv.shape == (len(new_positions), 2)
        assert uv.min() >= 0.0 and uv.max() <= 1.0

    def test_a_sphere_is_a_handful_of_sheets_and_every_face_has_texels(self):
        positions, faces = ball()
        _, new_faces, uv = sheets.unwrap_sheets(positions, faces, resolution=SIZE)
        assert owners(uv, new_faces) > 0.97

    def test_a_sphere_is_laid_out_as_the_front_and_back_seen_from_those_directions(self):
        positions, faces = ball()
        new_positions, new_faces, uv = sheets.unwrap_sheets(positions, faces, resolution=SIZE)
        front = np.nonzero(positions[faces].mean(axis=1)[:, 2] > 0.45)[0]  # facing +z squarely
        corners = new_positions[new_faces[front]]
        across = uv[new_faces[front]]
        order = np.argsort(corners[:, :, 0].mean(axis=1))  # a face further along +x lies further along u
        assert (
            np.corrcoef(corners[:, :, 0].mean(axis=1)[order], across[:, :, 0].mean(axis=1)[order])[0, 1]
            > 0.99
        )
        assert (
            np.corrcoef(corners[:, :, 1].mean(axis=1), across[:, :, 1].mean(axis=1))[0, 1] < -0.99
        )  # and further up lies further up the picture, v down

    def test_a_surface_behind_another_has_a_sheet_of_its_own(self):
        positions, faces = planes()
        _, new_faces, uv = sheets.unwrap_sheets(positions, faces, resolution=SIZE)
        assert owners(uv, new_faces) > 0.99  # sharing texels would leave the faces drawn first without any

    def test_the_head_has_more_texels_than_the_body(self):
        positions, faces = ball()
        head = positions[faces].mean(axis=1)[:, 1] > 0.0
        new_positions, new_faces, uv = sheets.unwrap_sheets(
            positions, faces, head, resolution=SIZE, head_density=2.0
        )
        corners = new_positions[new_faces]
        real = (
            np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
            / 2.0
        )
        ratio = uv_area(uv, new_faces) / real
        assert np.median(ratio[head]) / np.median(ratio[~head]) == pytest.approx(4.0, rel=0.25)

    def test_the_sheets_are_packed_whole_with_room_between(self):
        positions, faces = ball()
        _, new_faces, uv = sheets.unwrap_sheets(positions, faces, resolution=SIZE, padding=4)
        found, _ = bake.rasterise(uv, new_faces, SIZE)
        assert (found >= 0).mean() < 0.8


class TestLargeFaceUnderSmallOnes:
    def test_a_large_face_with_small_faces_over_part_of_it_goes_to_a_further_sheet(self):
        # a big triangle in the plane y = 0 and, 0.3 above it, a small one over part of it: both face up and look at the same texels from above
        big = np.array([[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
        small = np.array(
            [[0.2, 0.3, -0.45], [0.47, 0.3, -0.45], [0.33, 0.3, -0.2]]
        )  # inside the big one, over none of the four points a probe-poor test looks at
        positions = np.vstack(
            [small, big]
        )  # the small face first: where they share texels the later face, the big one, takes them
        faces = np.array([[0, 2, 1], [3, 5, 4]])
        new_positions, new_faces, uv = sheets.unwrap_sheets(
            positions, faces, None, resolution=256, minimum=1, tolerance=0.02
        )
        found, _ = bake.rasterise(uv, new_faces, 256)
        assert set(np.unique(found[found >= 0]).tolist()) == {
            0,
            1,
        }  # each of the two faces has texels of its own
