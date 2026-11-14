"""Tests for ``driver``: a scripted model chooses tools, and a change that scores worse is put back."""

import json
import os

import driver
import pipeline


def session(tmp_path, monkeypatch, replies, numbers):
    """A session over a character with no files, a model that gives ``replies`` in turn and a redo that measures ``numbers`` in turn."""
    monkeypatch.setattr(pipeline, 'paths', lambda name: (str(tmp_path), str(tmp_path)))
    asked, redone = iter(replies), iter(numbers)
    start = {'iou_front': 0.7, 'iou_back': 0.7, 'audit_failures': ['stretched triangles']}
    runs = []

    def redo(name):
        runs.append(json.load(open(os.path.join(tmp_path, 'overrides.json'))))
        return next(redone)

    made = driver.Session(
        'x',
        ask=lambda host, model, messages: next(asked),
        measure_now=lambda name: start,
        redo=redo,
        picture=lambda n, v: str(tmp_path / 'p.png'),
    )
    return made, runs


def call(name, **arguments):
    return {
        'role': 'assistant',
        'content': '',
        'tool_calls': [{'function': {'name': name, 'arguments': arguments}}],
    }


def test_a_change_that_scores_better_is_kept(tmp_path, monkeypatch):
    better = {'iou_front': 0.8, 'iou_back': 0.8, 'audit_failures': []}
    made, runs = session(
        tmp_path, monkeypatch, [call('set_fit', gender=1), call('finish', reason='done')], [better]
    )
    result = made.run()
    assert (
        result['held'] == {'gender': 1.0} and result['best'] < result['start'] and runs == [{'gender': 1.0}]
    )


def test_a_change_that_scores_worse_is_put_back_and_the_figure_rebuilt(tmp_path, monkeypatch):
    worse = {'iou_front': 0.5, 'iou_back': 0.5, 'audit_failures': ['a', 'b']}
    made, runs = session(
        tmp_path, monkeypatch, [call('set_fit', muscle=0.9), call('finish', reason='done')], [worse, {}]
    )
    result = made.run()
    assert result['held'] == {} and runs == [{'muscle': 0.9}, {}]


def test_a_weight_limit_is_held_as_the_upper_bound_of_the_weight_slider(tmp_path, monkeypatch):
    made, runs = session(
        tmp_path,
        monkeypatch,
        [call('set_fit', weight_max=0.4), call('finish', reason='done')],
        [{'iou_front': 0.9, 'iou_back': 0.9, 'audit_failures': []}],
    )
    made.run()
    assert runs == [{'weight_bounds': [0.0, 0.4]}]


def test_the_score_ranks_failures_before_overlap():
    few = {'iou_front': 0.6, 'iou_back': 0.6, 'audit_failures': []}
    many = {'iou_front': 0.9, 'iou_back': 0.9, 'audit_failures': ['x']}
    assert driver.score(few) < driver.score(many)


def test_the_score_ranks_skin_showing_after_failures_and_before_overlap():
    clean = {'iou_front': 0.6, 'iou_back': 0.6, 'audit_failures': [], 'skin_front': 0.01, 'skin_back': 0.0}
    showing = {'iou_front': 0.9, 'iou_back': 0.9, 'audit_failures': [], 'skin_front': 0.10, 'skin_back': 0.0}
    failing = {'iou_front': 0.9, 'iou_back': 0.9, 'audit_failures': ['x'], 'skin_front': 0.0, 'skin_back': 0.0}
    assert driver.score(clean) < driver.score(showing) < driver.score(failing)
