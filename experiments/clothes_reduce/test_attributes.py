"""Tests for ``attributes``: the settings a model's answer gives, with the model scripted."""

import attributes
from PIL import Image


def test_a_male_child_answer_gives_a_male_body_on_the_child_age_slider():
    assert attributes.fit_settings(attributes.settings_for({'body_type': 'male', 'age': 'child'})) == {'gender': 1.0, 'age': 0.2}


def test_a_female_adult_answer_gives_a_female_body_at_twenty_five():
    assert attributes.fit_settings(attributes.settings_for({'body_type': 'female', 'age': 'adult'})) == {'gender': 0.0, 'age': 0.5}


def test_a_two_view_sheet_is_shown_to_the_model_as_its_front_view(tmp_path):
    sheet = tmp_path / 'person.png'
    Image.new('RGB', (1216, 832), (10, 200, 10)).save(sheet)
    seen = []

    def asker(host, model, image):
        seen.append(Image.open(__import__('io').BytesIO(image)).size)
        return {'body_type': 'female', 'age': 'elderly'}

    found = attributes.describe(str(sheet), 'http://x', 'm', asker)
    assert attributes.fit_settings(found) == {'gender': 0.0, 'age': 0.9} and seen == [(608, 832)]


def test_the_hair_answer_names_an_engine_hair_asset_and_a_colour():
    found = attributes.settings_for({'body_type': 'female', 'age': 'adult', 'hair_style': 'bob', 'hair_colour': 'black'})
    assert found['hair'] == 'bob01' and found['hair_colour'] == 'black'


def test_bald_and_covered_heads_have_no_hair_asset():
    for style in ('bald', 'covered'):
        found = attributes.settings_for({'body_type': 'male', 'age': 'adult', 'hair_style': style, 'hair_colour': 'brown'})
        assert found['hair'] == 'none'


def test_every_hair_style_the_model_may_answer_has_an_asset_or_none():
    from openglcontext_people.clothing import SLOTS

    offered = set(SLOTS['hair'][1]) | {'none'}
    assert set(attributes.HAIR.values()) <= offered
    assert set(attributes.HAIR) == set(attributes.SCHEMA['properties']['hair_style']['enum'])


def test_the_fit_settings_are_the_body_fields_only():
    found = attributes.settings_for({'body_type': 'male', 'age': 'child', 'hair_style': 'short', 'hair_colour': 'blonde'})
    assert attributes.fit_settings(found) == {'gender': 1.0, 'age': 0.2}


def test_the_build_answer_is_carried_and_defaults_to_average():
    assert attributes.settings_for({'body_type': 'male', 'age': 'adult', 'hair_style': 'short', 'hair_colour': 'black', 'build': 'obese'})['build'] == 'obese'
    assert attributes.settings_for({'body_type': 'male', 'age': 'adult'})['build'] == 'average'
