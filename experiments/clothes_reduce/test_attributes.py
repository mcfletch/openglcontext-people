"""Tests for ``attributes``: the settings a model's answer gives, with the model scripted."""

import attributes
from PIL import Image


def test_a_male_child_answer_gives_a_male_body_on_the_child_age_slider():
    assert attributes.settings_for({'body_type': 'male', 'age': 'child'}) == {'gender': 1.0, 'age': 0.2}


def test_a_female_adult_answer_gives_a_female_body_at_twenty_five():
    assert attributes.settings_for({'body_type': 'female', 'age': 'adult'}) == {'gender': 0.0, 'age': 0.5}


def test_a_two_view_sheet_is_shown_to_the_model_as_its_front_view(tmp_path):
    sheet = tmp_path / 'person.png'
    Image.new('RGB', (1216, 832), (10, 200, 10)).save(sheet)
    seen = []

    def asker(host, model, image):
        seen.append(Image.open(__import__('io').BytesIO(image)).size)
        return {'body_type': 'female', 'age': 'elderly'}

    assert attributes.describe(str(sheet), 'http://x', 'm', asker) == {
        'gender': 0.0,
        'age': 0.9,
    } and seen == [(608, 832)]
