import loft
import numpy as np
import pytest


def legs(rows=100, cols=60, crotch=40):
    """A body mask: a torso above ``crotch`` and two legs below, with a gap in the middle."""
    m = np.zeros((rows, cols), bool)
    m[:crotch, 15:45] = True
    m[crotch:, 15:28] = True
    m[crotch:, 32:45] = True
    return m


def test_a_gap_between_the_legs_is_a_run_of_false_with_true_on_both_sides():
    row = np.array([0, 1, 1, 0, 0, 1, 0, 1], bool)
    assert loft.gap_runs(row) == [(3, 5), (6, 7)]
    assert loft.gap_runs(np.array([0, 0, 1, 1, 0], bool)) == []


def person_with(rows=200, cols=100, hips=100, hem=None, apart=False):
    """A person's mask: a torso above the hips, then either two legs (``apart`` leaves a gap between them) or a robe down to row ``hem``."""
    m = np.zeros((rows, cols), bool)
    m[:hips, 30:70] = True
    if hem is None:
        if apart:
            m[hips:, 30:47] = True
            m[hips:, 53:70] = True
        else:
            m[hips:, 40:60] = True
    else:
        m[hips:hem, 25:75] = True
        m[hem:, 40:47] = True
        m[hem:, 53:60] = True
    return m


def test_a_robe_hanging_below_the_knees_is_found_with_its_hem():
    person = person_with(hem=170)
    first, hem = loft.find_skirt(person, hips=100, middle=50)
    assert first == 100 and hem == 169


def test_trousers_with_a_gap_between_the_legs_are_not_a_skirt():
    assert loft.find_skirt(person_with(apart=True), hips=100, middle=50) is None


def test_legs_together_that_are_narrower_than_the_hips_are_not_a_skirt():
    assert loft.find_skirt(person_with(), hips=100, middle=50) is None


def test_a_short_skirt_that_ends_above_the_knees_is_not_lofted():
    assert loft.find_skirt(person_with(hem=125), hips=100, middle=50) is None


class View:
    def __init__(self, view, colour):
        import silhouette

        self.camera = silhouette.Camera(view, 200, 100.0, 100.0, 180.0)
        self.photo = np.zeros((200, 200, 3), np.uint8)
        self.photo[:] = colour
        self.mask = np.ones((200, 200), bool)


def test_the_profile_follows_the_width_of_the_silhouette_and_never_goes_inside_the_body():
    import silhouette

    camera = silhouette.Camera('front', 200, 100.0, 100.0, 180.0)  # 100 px per metre, feet at row 180
    person = np.zeros((200, 200), bool)
    for r in range(80, 180):
        half = 20 + (r - 80) * 0.5  # widening downward
        person[r, int(100 - half) : int(100 + half)] = True
    body = np.array(
        [[x, y, z] for y in np.linspace(0.0, 1.0, 41) for x in (-0.15, 0.15) for z in (-0.1, 0.1)]
    )
    rings = loft.profile(person, camera, top=1.0, hem=0.2, body=body)
    assert rings['y'][0] == 1.0 and rings['y'][-1] == 0.2
    assert (np.diff(rings['a']) > -1e-6).all() and rings['a'][-1] > rings['a'][0]
    assert (rings['a'] >= 0.15 + 0.02 - 1e-9).all() and (rings['b'] >= 0.1 + 0.02 - 1e-9).all()


def test_the_loft_is_a_closed_tube_of_the_requested_rings():
    rings = {
        'y': np.array([1.0, 0.5, 0.0]),
        'a': np.full(3, 0.3),
        'x': np.zeros(3),
        'b': np.full(3, 0.2),
        'z': np.zeros(3),
    }
    positions, triangles, uv = loft.loft(rings, around=16)
    assert (
        positions.shape == (3 * 17, 3)
        and len(triangles) == 2 * 2 * 16
        and uv[:, 1].max() == 1.0
        and uv[:, 1].min() == 0.0
    )
    assert np.allclose(positions[:, 0] ** 2 / 0.09 + positions[:, 2] ** 2 / 0.04, 1.0)


def test_a_texel_facing_the_camera_takes_that_views_photograph():
    rings = {
        'y': np.array([1.0, 0.5, 0.0]),
        'a': np.full(3, 0.3),
        'x': np.zeros(3),
        'b': np.full(3, 0.2),
        'z': np.zeros(3),
    }
    picture = loft.colours(
        rings, [View('front', (255, 0, 0)), View('back', (0, 0, 255))], width=64, height=16
    )
    assert (
        picture[8, 16, 0] > 200 and picture[8, 48, 2] > 200
    )  # angle 90 degrees faces +z (front), 270 faces -z (back)


def test_the_profile_takes_the_central_blob_of_a_row_not_arms_held_out_beside_it():
    import silhouette

    camera = silhouette.Camera('front', 200, 100.0, 100.0, 180.0)
    person = np.zeros((200, 200), bool)
    person[60:180, 80:120] = True  # a body 40 px wide
    person[100:110, 5:60] = True  # a hand held out on one side, with background between it and the body
    rings = loft.profile(person, camera, top=0.75, hem=0.7, body=np.zeros((0, 3)))
    assert rings['a'][0] < 0.25


def test_a_texel_at_the_edge_of_the_silhouette_takes_the_cloth_not_the_background():
    rings = {
        'y': np.array([1.0, 0.5, 0.0]),
        'a': np.full(3, 0.5),
        'x': np.zeros(3),
        'b': np.full(3, 0.2),
        'z': np.zeros(3),
    }
    view = View('front', (255, 0, 0))
    view.photo[:, :60] = (200, 200, 200)  # background left of the person
    view.photo[:, 140:] = (200, 200, 200)  # and right of it
    view.mask = np.zeros((200, 200), bool)
    view.mask[:, 60:140] = True  # the person is 80 px wide; the ring is 100 px wide
    picture = loft.colours(rings, [view], width=64, height=16, inset=1.0)
    assert (picture[8, :, 0] > 250).all()


def test_a_shell_wider_than_the_cloth_in_the_photograph_still_shows_the_cloth_across_its_whole_width():
    rings = {
        'y': np.array([1.0, 0.5, 0.0]),
        'a': np.full(3, 0.9),
        'x': np.zeros(3),
        'b': np.full(3, 0.2),
        'z': np.zeros(3),
    }  # a shell 1.8 m wide
    view = View('front', (200, 200, 200))
    view.photo[:, 80:100] = (
        255,
        0,
        0,
    )  # the cloth in the photograph is 40 px wide: its left half red, its right half blue
    view.photo[:, 100:120] = (0, 0, 255)
    view.mask = np.zeros((200, 200), bool)
    view.mask[:, 80:120] = True
    picture = loft.colours(rings, [view], width=64, height=16, inset=1.0)
    front = picture[8, 4:30]  # angles from +x round to -x through +z, the side facing the camera
    assert front[:, 2].max() > 200 and front[:, 0].max() > 200  # both halves of the photographed cloth appear
    assert not (picture[8, :, 0] == 200).any()  # and none of the background


def test_the_top_of_the_profile_hugs_the_body_and_opens_to_the_silhouette_below():
    import silhouette

    camera = silhouette.Camera('front', 200, 100.0, 100.0, 180.0)
    person = np.zeros((200, 200), bool)
    person[:180, 40:160] = True  # a silhouette 1.2 m wide
    body = np.array(
        [[x, y, z] for y in np.linspace(0.0, 1.2, 25) for x in (-0.15, 0.15) for z in (-0.1, 0.1)]
    )
    rings = loft.profile(person, camera, top=1.0, hem=0.2, body=body)
    assert abs(rings['a'][0] - 0.17) < 0.06                                  # smoothing pulls the first ring a little toward the rings below
    assert rings['a'][-1] > 0.55 and (np.diff(rings['a'][:4]) >= 0).all()


def test_a_side_silhouette_gives_the_depth_and_the_middle_of_the_cloth():
    import silhouette

    front = silhouette.Camera('front', 200, 100.0, 100.0, 180.0)
    side = silhouette.Camera('side', 200, 100.0, 100.0, 180.0)
    person = np.zeros((200, 200), bool)
    person[:180, 40:160] = True  # 1.2 m wide
    in_profile = np.zeros((200, 200), bool)
    in_profile[:180, 90:130] = True  # 0.4 m deep, from 0.1 m behind the body's middle to 0.3 m ahead of it
    body = np.array([[x, y, z] for y in np.linspace(0.0, 1.2, 25) for x in (-0.15, 0.15) for z in (-0.1, 0.1)])
    rings = loft.profile(person, front, top=1.0, hem=0.2, body=body, side=(in_profile, side))
    assert rings['b'][-1] == pytest.approx(0.2, abs=0.03)
    assert rings["z"][-1] == pytest.approx(0.1, abs=0.03)
    plain = loft.profile(person, front, top=1.0, hem=0.2, body=body)
    assert plain['b'][-1] > 0.4  # without the side view the depth is a share of the width
