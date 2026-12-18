import numpy as np
import project
import silhouette


def quad_mesh():
    """A unit quad standing in the x-y plane facing +z, its UV filling the square: (positions, triangles, normals, uv)."""
    P = np.array([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 1.0, 0.0], [-0.5, 1.0, 0.0]])
    T = np.array([[0, 1, 2], [0, 2, 3]])
    N = np.tile([0.0, 0.0, 1.0], (4, 1))
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    return P, T, N, uv


class View:
    """A front view of a photograph in which the left half of the quad is red and the right half green, with the quad's nearest surface at z = 0."""

    def __init__(self):
        self.camera = silhouette.Camera('front', 100, 100.0, 50.0, 100.0)
        self.photo = np.zeros((100, 100, 3), np.float32)
        self.photo[:, :50] = (255, 0, 0)
        self.photo[:, 50:] = (0, 255, 0)
        self.mask = np.ones((100, 100), bool)
        self.depth = np.zeros((100, 100))


def test_the_atlas_takes_each_surface_points_colour_from_the_photograph_pixel_it_projects_to():
    P, T, N, uv = quad_mesh()
    atlas = project.bake(P, T, N, uv, [View()], size=64)
    left, right = atlas[32, 8], atlas[32, 56]
    assert left[0] > 200 and left[1] < 60 and right[1] > 200 and right[0] < 60


def test_a_point_hidden_behind_nearer_surface_takes_nothing_from_that_view():
    P, T, N, uv = quad_mesh()
    view = View()
    view.depth[:, :50] = 0.5  # something half a metre nearer hides the left half
    atlas = project.bake(P, T, N, uv, [view], size=64)
    assert atlas[32, 56, 1] > 200  # the right half is still seen
    assert (
        atlas[32, 8].tolist() == atlas[32, 56].tolist() or atlas[32, 8, 0] < 100
    )  # the hidden half is filled from its neighbour, not red


def test_points_facing_away_from_the_camera_are_not_taken_from_it():
    P, T, N, uv = quad_mesh()
    N = -N
    view = View()
    back = View()
    back.camera = silhouette.Camera('back', 100, 100.0, 50.0, 100.0)
    back.photo[:] = (0, 0, 255)
    atlas = project.bake(P, T, N, uv, [view, back], size=32)
    assert atlas[16, 16, 2] > 200


def test_a_texel_no_view_sees_takes_the_nearest_views_pixel_at_its_position_not_a_distant_texel():
    P, T, N, uv = quad_mesh()
    N = -N  # the whole surface faces away from the one view
    atlas = project.bake(P, T, N, uv, [View()], size=64)
    assert (
        atlas[32, 8, 0] > 200 and atlas[32, 56, 1] > 200
    )  # left red and right green, as the photograph has them at those positions


def test_a_fallback_view_counts_only_where_the_other_views_see_a_point_poorly():
    P, T, N, uv = quad_mesh()
    sure, extra = View(), View()
    sure.photo[:] = (255, 0, 0)
    extra.photo[:] = (0, 0, 255)
    extra.fallback = True
    atlas = project.bake(P, T, N, uv, [extra, sure], size=32)
    assert (
        atlas[16, 16, 0] > 250 and atlas[16, 16, 2] < 5
    )  # a view that faces the point squarely leaves nothing for the fallback
    assert project.bake(P, T, N, uv, [extra], size=32)[16, 16, 2] > 250  # alone it is the whole answer
    slanted = np.tile([0.0, np.sqrt(1 - 0.3**2), 0.3], (4, 1))  # facing the camera at 0.3
    grazing = project.bake(P, T, slanted, uv, [extra, sure], size=32)
    assert 60 < grazing[16, 16, 2] < 200  # a view that only grazes the point shares it
