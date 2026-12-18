"""Garments from the MakeHuman pack, fitted to shaped bodies."""

import zipfile

import numpy as np
import pytest

from openglcontext_people.bodyshape import Macros
from openglcontext_people.clothing import SLOTS, AssetPack, Garment, LicenceError, catalogue, licence_of


def every_garment():
    return [(slot, name) for slot, (_, names) in SLOTS.items() for name in names]


@pytest.mark.parametrize('slot,name', every_garment())
def test_every_garment_in_the_catalogue_loads_and_fits_the_default_body(shaper, pack, slot, name):
    if name not in catalogue(pack)[slot]:
        pytest.skip('%s is in an archive that is not installed' % name)
    garment = Garment.load(pack, slot, name)
    fitted = garment.fit(shaper.shape(Macros()))
    assert fitted.shape == (len(garment.anchors), 3)
    assert np.isfinite(fitted).all()
    assert garment.mesh.triangles.max() < len(garment.mesh.source)


def test_a_garment_follows_the_height_of_the_body(shaper, pack):
    garment = Garment.load(pack, 'outfit', 'male_casualsuit01')
    short, tall = shaper.shape(Macros(gender=1, height=0.0)), shaper.shape(Macros(gender=1, height=1.0))
    top_short, top_tall = garment.fit(short)[:, 1].max(), garment.fit(tall)[:, 1].max()
    body = shaper.base.groups['body'].source
    assert top_tall / top_short == pytest.approx(tall[body, 1].max() / short[body, 1].max(), rel=0.06)


def test_a_garment_follows_the_weight_of_the_body(shaper, pack):
    garment = Garment.load(pack, 'outfit', 'male_casualsuit01')
    thin = garment.fit(shaper.shape(Macros(gender=1, weight=0.0)))
    heavy = garment.fit(shaper.shape(Macros(gender=1, weight=1.0)))
    waist = (thin[:, 1] > 0.95) & (thin[:, 1] < 1.1) & (np.abs(thin[:, 0]) < 0.3)
    assert np.ptp(heavy[waist, 0]) > np.ptp(thin[waist, 0]) + 0.02


def test_suits_and_shoes_hide_the_body_under_them_and_hair_hides_nothing(shaper, pack):
    body = shaper.base.groups['body']
    hidden = {
        name: Garment.load(pack, slot, name).hidden_body_triangles(body).sum()
        for slot, name in (('outfit', 'male_worksuit01'), ('shoes', 'shoes01'), ('hair', 'short04'))
    }
    assert hidden['male_worksuit01'] > 3000
    assert hidden['shoes01'] > 100
    assert hidden['short04'] == 0


def test_garment_skin_weights_are_normalised_and_follow_the_bound_bones(figure, rig):
    garment = figure.pieces('outfit', 'male_casualsuit01')[0]
    bones, weights = garment.influences(figure.weights)
    assert np.allclose(weights.sum(axis=1), 1.0, atol=1e-5)
    # The collar binds to the head and neck, the hem to the hips and spine.
    names = np.asarray(rig.names)
    top = np.argmax(garment.fit(figure.positions)[:, 1])
    assert names[bones[top, 0]] in ('neck', 'head', 'upperChest', 'leftShoulder', 'rightShoulder')


HEADERS = {
    'a license line': (['# header', 'license CC-0', 'author someone'], 'cc0'),
    'a license line naming a restriction': (['license AGPL3 (see also http://example.org)'], 'agpl3'),
    'a licence in the comments': (['# Cortu Johnstone - CC0'], 'cc0'),
    'the release notice of the system assets': (
        ['# This asset was explicitly released as CC0 in september 2020.'],
        'cc0',
    ),
    'attribution required': (['# licensed CC BY 4.0'], 'cc-by'),
    'a comment spelled with an underscore': (['# license CC_by'], 'cc-by'),
    'a comment with no separator': (['# license CCBY'], 'cc-by'),
    'a comment with a version': (['# license CC BY 4.0'], 'cc-by'),
    'a comment with a different version': (['# license CC-BY 3.0'], 'cc-by'),
    'share-alike is not plain attribution': (['# license CC-BY-SA 4.0'], 'cc-by-sa'),
    'nothing': (['name x', 'obj_file x.obj'], 'unknown'),
}


@pytest.mark.parametrize('lines,expected', HEADERS.values(), ids=HEADERS.keys())
def test_the_licence_of_a_header_is_read_from_the_file(lines, expected):
    assert licence_of(lines) == expected


def make_archive(tmp_path, name, members):
    path = tmp_path / name
    with zipfile.ZipFile(path, 'w') as archive:
        for member, text in members.items():
            archive.writestr(member, text)
    return path


def test_a_garment_whose_header_says_agpl_is_refused_whatever_its_pack_says(tmp_path):
    path = make_archive(tmp_path, 'pack_cc0.zip', {'clothes/boots/boots.mhclo': 'license AGPL3\nauthor x\n'})
    with pytest.raises(LicenceError, match="'agpl3'"):
        Garment.load(AssetPack(path, extras=[]), 'shoes', 'boots')


def test_a_garment_with_no_licence_is_refused(tmp_path):
    path = make_archive(tmp_path, 'pack.zip', {'clothes/boots/boots.mhclo': 'name boots\n'})
    with pytest.raises(LicenceError, match="'unknown'"):
        Garment.load(AssetPack(path, extras=[]), 'shoes', 'boots')


def test_an_asset_pack_reads_members_across_its_archives(tmp_path):
    first = make_archive(tmp_path, 'first.zip', {'a.txt': 'one', 'both.txt': 'first'})
    second = make_archive(tmp_path, 'second.zip', {'b.txt': 'two', 'both.txt': 'second'})
    pack = AssetPack(first, extras=[second])
    assert (pack.read('a.txt'), pack.read('b.txt'), pack.read('both.txt')) == (b'one', b'two', b'first')
    assert pack.has('b.txt') and not pack.has('c.txt')
    with pytest.raises(KeyError):
        pack.read('c.txt')


def test_the_catalogue_offers_only_the_garments_the_archives_hold(tmp_path):
    path = make_archive(
        tmp_path, 'pack.zip', {'clothes/shoes01/shoes01.mhclo': '', 'hair/bob01/bob01.mhclo': ''}
    )
    offered = catalogue(AssetPack(path, extras=[]))
    assert offered['shoes'] == ['none', 'shoes01']
    assert offered['hair'] == ['none', 'bob01']
    assert offered['hat'] == ['none']


def test_every_garment_the_catalogue_offers_is_cc0_or_cc_by(pack):
    for slot, names in catalogue(pack).items():
        for name in names[1:]:
            assert Garment.load(pack, slot, name, texture_size=8).licence in ('cc0', 'cc-by'), (slot, name)


def test_a_material_naming_a_missing_picture_gives_the_garment_its_diffuse_colour(tmp_path, shaper):
    members = {
        'clothes/boots/boots.mhclo': (
            '# author tester\n# license CC0\nobj_file boots.obj\nmaterial boots.mhmat\n'
            'x_scale 0 1 1.0\ny_scale 0 1 1.0\nz_scale 0 1 1.0\nverts 0\n 0 1 2 1.0 0.0 0.0 0.0 0.0 0.0\n'
        ),
        'clothes/boots/boots.obj': 'v 0 0 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 1/2 1/3\n',
        'clothes/boots/boots.mhmat': 'diffuseColor 0.5 0.25 0.125\ndiffuseTexture missing.png\n',
    }
    garment = Garment.load(AssetPack(make_archive(tmp_path, 'p.zip', members), extras=[]), 'shoes', 'boots')
    assert garment.texture is None
    assert garment.colour == (0.5, 0.25, 0.125)
    assert garment.author == 'tester'


def test_a_textured_garment_keeps_a_white_base_colour(pack):
    assert Garment.load(pack, 'outfit', 'male_casualsuit01', texture_size=8).colour == (1.0, 1.0, 1.0)


def test_a_cc_by_garment_is_loaded_and_asks_for_its_authors_credit(tmp_path):
    members = {
        'clothes/boots/boots.mhclo': (
            '# author punkduck\n# license CC BY 4.0\nobj_file boots.obj\n'
            'x_scale 0 1 1.0\ny_scale 0 1 1.0\nz_scale 0 1 1.0\nverts 0\n 0 1 2 1.0 0.0 0.0 0.0 0.0 0.0\n'
        ),
        'clothes/boots/boots.obj': 'v 0 0 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 1/2 1/3\n',
    }
    garment = Garment.load(AssetPack(make_archive(tmp_path, 'p.zip', members), extras=[]), 'shoes', 'boots')
    assert garment.licence == 'cc-by'
    assert garment.credit == 'boots by punkduck (CC BY)'


def test_a_cc0_garment_asks_for_no_credit(pack):
    assert Garment.load(pack, 'outfit', 'male_casualsuit01', texture_size=8).credit == ''


def test_share_alike_is_refused_by_default(tmp_path):
    path = make_archive(tmp_path, 'p.zip', {'clothes/boots/boots.mhclo': '# license CC-BY-SA 4.0\n'})
    with pytest.raises(LicenceError, match='cc-by-sa'):
        Garment.load(AssetPack(path, extras=[]), 'shoes', 'boots')


def tiny_garment(extra_header='', material=''):
    return {
        'clothes/cap/cap.mhclo': (
            '# author tester\n# license CC BY 4.0\nobj_file cap.obj\n'
            + ('material cap.mhmat\n' if material else '')
            + extra_header
            + 'verts 0\n 0 1 2 1.0 0.0 0.0 0.1 0.0 0.0\n'
        ),
        'clothes/cap/cap.obj': 'v 0 0 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 1/2 1/3\n',
        **({'clothes/cap/cap.mhmat': material, 'clothes/cap/cap.png': 'not a picture'} if material else {}),
    }


def test_a_garment_with_no_scale_line_for_an_axis_is_not_scaled_along_it(tmp_path):
    pack = AssetPack(make_archive(tmp_path, 'p.zip', tiny_garment('y_scale 0 1 1.0\n')), extras=[])
    garment = Garment.load(pack, 'hat', 'cap')
    assert garment.scales[0] is None and garment.scales[2] is None and garment.scales[1] is not None
    base = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    assert garment.scale_factors(base)[[0, 2]].tolist() == [1.0, 1.0]
    np.testing.assert_allclose(garment.fit(base)[0], [0.01, 0.0, 0.0])


def test_a_texture_that_cannot_be_read_leaves_the_garment_with_its_colour(tmp_path):
    material = 'diffuseColor 0.4 0.3 0.2\ndiffuseTexture cap.png\n'
    pack = AssetPack(make_archive(tmp_path, 'p.zip', tiny_garment(material=material)), extras=[])
    garment = Garment.load(pack, 'hat', 'cap')
    assert garment.texture is None and garment.colour == (0.4, 0.3, 0.2)
