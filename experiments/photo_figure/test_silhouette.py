import numpy as np
import pytest
import silhouette


def test_a_camera_fitted_to_a_mask_puts_the_body_on_it():
    P = np.array([[x, y, 0.0] for x in np.linspace(-0.3, 0.3, 7) for y in np.linspace(0.0, 1.8, 19)])
    mask = np.zeros((400, 400), bool)
    mask[50:350, 150:250] = True  # 300 rows tall, 100 columns wide
    camera = silhouette.Camera.fitted('front', mask, P)
    assert camera.scale == pytest.approx(300 / 1.8, rel=0.01)
    xy = camera.project(P)
    assert xy[:, 1].min() == pytest.approx(50, abs=2) and xy[:, 1].max() == pytest.approx(350, abs=2)
    assert 0.5 * (xy[:, 0].min() + xy[:, 0].max()) == pytest.approx(200, abs=1)


def test_the_window_of_a_camera_maps_the_square_view_to_the_unit_window():
    camera = silhouette.Camera('front', 400, 200.0, 220.0, 380.0)
    centre, extent = camera.window()
    assert extent == pytest.approx(1.0)
    assert centre[0] == pytest.approx((200 - 220) / 200) and centre[1] == pytest.approx((380 - 200) / 200)


def test_the_back_view_is_the_front_turned_about_the_vertical():
    P = np.array([[0.2, 1.0, 0.0]])
    front = silhouette.Camera('front', 400, 200.0, 200.0, 380.0).project(P)
    back = silhouette.Camera('back', 400, 200.0, 200.0, 380.0).project(P)
    assert front[0, 0] - 200 == pytest.approx(-(back[0, 0] - 200))


def test_a_narrow_array_is_centred_in_a_square():
    out = silhouette.square(np.ones((10, 4), bool), 10)
    assert out.shape == (10, 10) and out[:, 3:7].all() and not out[:, :3].any()


def test_coordinate_search_finds_the_minimum_of_a_separable_bowl():
    import bodyfit

    x, value = bodyfit.coordinate_search(
        lambda v: float(((v - [0.3, -0.7]) ** 2).sum()), [0.0, 0.0], [0.4, 0.4], [(-1, 1), (-1, 1)], rounds=8
    )
    assert x == pytest.approx([0.3, -0.7], abs=0.05) and value < 0.01


def test_coordinate_search_stays_within_its_bounds():
    import bodyfit

    x, _ = bodyfit.coordinate_search(
        lambda v: float(-v.sum()), [0.0, 0.0], [0.5, 0.5], [(-1, 0.6), (-1, 0.2)], rounds=6
    )
    assert x == pytest.approx([0.6, 0.2])


def test_a_view_can_ignore_rows_so_that_a_silhouette_only_scores_above_them():
    import bodyfit

    person = np.zeros((40, 40), bool)
    person[:, 10:30] = True
    body = np.zeros((40, 40), bool)
    body[:20, 10:30] = True  # the body matches the person above row 20 only
    views = bodyfit.Views({'front': person}, 40, ignore=(20, 39))
    assert silhouette.iou(views.cleared(body, views.ignore), views.masks['front']) == pytest.approx(1.0)


def test_in_the_side_view_the_front_of_the_body_is_to_the_right():
    camera = silhouette.Camera('side', 400, 200.0, 200.0, 380.0)
    ahead = camera.project(np.array([[0.0, 1.0, 0.2]]))
    behind = camera.project(np.array([[0.0, 1.0, -0.2]]))
    assert ahead[0, 0] > 200 > behind[0, 0]
    assert ahead[0, 1] == pytest.approx(180)
    assert camera.project(np.array([[0.3, 1.0, 0.0]]))[0, 0] == pytest.approx(
        200
    )  # a step sideways does not move it across the view


def test_the_window_of_a_side_camera_is_offset_along_depth():
    camera = silhouette.Camera('side', 400, 200.0, 220.0, 380.0)
    centre, extent = camera.window()
    assert extent == pytest.approx(1.0)
    assert centre == pytest.approx((0.0, (380 - 200) / 200, (200 - 220) / 200))


def test_a_side_camera_is_fitted_to_the_depth_of_the_body():
    P = np.array([[0.0, y, z] for z in np.linspace(-0.1, 0.3, 5) for y in np.linspace(0.0, 1.8, 19)])
    mask = np.zeros((400, 400), bool)
    mask[50:350, 100:180] = True
    camera = silhouette.Camera.fitted('side', mask, P)
    xy = camera.project(P)
    assert 0.5 * (xy[:, 0].min() + xy[:, 0].max()) == pytest.approx(140, abs=1)


def test_the_depth_of_a_point_is_its_distance_towards_the_camera():
    P = np.array([[0.3, 1.0, 0.2]])
    assert silhouette.toward('front', P)[0] == pytest.approx(0.2)
    assert silhouette.toward('back', P)[0] == pytest.approx(-0.2)
    assert silhouette.toward('side', P)[0] == pytest.approx(-0.3)
