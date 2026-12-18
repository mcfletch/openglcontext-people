"""Deciding whether a figure keeps its edge-driven geometry, and the order of the head steps."""

import head_pipeline


class TestKeepEdgePass:
    def test_a_pass_that_raises_edge_fidelity_is_kept(self):
        assert head_pipeline.keep_edge_pass({'edges': 0.80, 'colour': 7.0}, {'edges': 0.88, 'colour': 5.0})

    def test_a_small_fall_is_within_tolerance(self):
        assert head_pipeline.keep_edge_pass({'edges': 0.85, 'colour': 7.0}, {'edges': 0.84, 'colour': 6.5})

    def test_a_larger_fall_is_refused(self):
        assert not head_pipeline.keep_edge_pass(
            {'edges': 0.845, 'colour': 9.6}, {'edges': 0.716, 'colour': 9.3}
        )

    def test_a_pass_with_no_measure_before_or_after_is_not_kept(self):
        assert not head_pipeline.keep_edge_pass(None, {'edges': 0.9, 'colour': 5.0})
        assert not head_pipeline.keep_edge_pass({'edges': 0.9, 'colour': 5.0}, None)


class TestSteps:
    def test_the_head_steps_run_in_the_order_the_stages_need(self):
        names = [step[0] for step in head_pipeline.steps(edges=True)]
        last_cameras = len(names) - 1 - names[::-1].index('face_cameras')
        assert names[0] == 'face_cameras'  # the pairs and fields to correct by are measured first
        assert (
            names.index('conform_head')
            < names.index('graft_head')
            < names.index('face_landmarks')
            < last_cameras
        )
        assert (
            last_cameras
            < names.index('apply_labels')
            < names.index('smooth_head')
            < names.index('apply_bake')
        )

    def test_the_landmark_pass_does_not_use_edge_fields(self):
        assert ('conform_head', ['--edges']) not in [(n, a) for n, a, *_ in head_pipeline.steps(edges=False)]
        assert ('conform_head', ['--edges']) in [(n, a) for n, a, *_ in head_pipeline.steps(edges=True)]


class TestParametricSteps:
    def test_the_fitted_head_is_made_before_it_is_grafted_and_there_are_no_conform_passes(self):
        names = [step[0] for step in head_pipeline.parametric_steps()]
        assert names[0] == 'parametric_head'
        assert names.index('parametric_head') < names.index('graft_head') < names.index('face_landmarks')
        assert names.index('face_landmarks') < names.index('face_cameras') < names.index('apply_bake')
        assert 'conform_head' not in names
        assert (
            names.index('apply_labels') < names.index('parametric_head', 1) < names.index('smooth_head')
        )  # the clothing faces on the head are hair before it is smoothed
