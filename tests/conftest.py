"""Fixtures that build a figure, skipping where the MakeHuman data or the asset archive is missing."""

import pytest

from opengl_people.bodyshape import Macros, Shaper, default_data_dir
from opengl_people.clips import Clips
from opengl_people.clothing import AssetPack
from opengl_people.figure import Figure
from opengl_people.motion import SOURCE, retarget_clips
from opengl_people.rigging import Rig


@pytest.fixture(scope='session')
def shaper() -> Shaper:
    if not (default_data_dir() / 'targets' / 'target.json').exists():
        pytest.skip('MakeHuman data not fetched: run opengl-people-fetch')
    return Shaper()


@pytest.fixture(scope='session')
def pack() -> AssetPack:
    found = AssetPack()
    if not found.available:
        pytest.skip('the MakeHuman system-assets pack is not in blender-asset-packs/')
    return found


@pytest.fixture(scope='session')
def rig(shaper: Shaper) -> Rig:
    if not (shaper.data / 'rigs' / 'standard' / 'rig.game_engine.json').exists():
        pytest.skip('rig data not fetched: run opengl-people-fetch')
    return Rig.load(shaper.data)


@pytest.fixture(scope='session')
def clips(shaper: Shaper, rig: Rig) -> Clips:
    if not SOURCE.exists():
        pytest.skip('grass-clumps/ual is missing')
    rest = rig.rest_translations(rig.heads(shaper.shape(Macros())))
    return retarget_clips(rig, rest)


@pytest.fixture
def figure(shaper: Shaper, rig: Rig, clips: Clips, pack: AssetPack) -> Figure:
    made = Figure(shaper, rig, clips, pack)
    made.dress({'hair': 'short04', 'outfit': 'male_casualsuit01', 'shoes': 'shoes02', 'hat': 'none'})
    made.reshape(Macros(gender=1.0), {})
    return made
