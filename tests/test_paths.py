"""The cache directory, atomic writes and the values a command line names."""

import pytest

from openglcontext_people import paths
from openglcontext_people.generate import parse_values


def test_cache_directory_follows_xdg_cache_home(monkeypatch, tmp_path):
    monkeypatch.setattr(paths.sys, 'platform', 'linux')
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    assert paths.cache_directory() == tmp_path / 'openglcontext-people'


def test_cache_directory_falls_back_to_the_home_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(paths.sys, 'platform', 'linux')
    monkeypatch.delenv('XDG_CACHE_HOME', raising=False)
    monkeypatch.setattr(paths.Path, 'home', classmethod(lambda cls: tmp_path))
    assert paths.cache_directory() == tmp_path / '.cache' / 'openglcontext-people'


def test_cache_directory_uses_localappdata_on_windows(monkeypatch, tmp_path):
    monkeypatch.setattr(paths.sys, 'platform', 'win32')
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    assert paths.cache_directory() == tmp_path / 'openglcontext-people'


def test_write_atomic_creates_the_directory_and_replaces_whole(tmp_path):
    target = tmp_path / 'a' / 'b' / 'file.bin'
    paths.write_atomic(target, b'one')
    paths.write_atomic(target, b'two')
    assert target.read_bytes() == b'two'
    assert [p.name for p in target.parent.iterdir()] == ['file.bin']


def test_write_atomic_leaves_no_partial_file_when_the_rename_fails(tmp_path, monkeypatch):
    target = tmp_path / 'file.bin'
    target.write_bytes(b'old')

    def refuse(source, destination):
        raise OSError('no')

    monkeypatch.setattr(paths.os, 'replace', refuse)
    with pytest.raises(OSError, match='no'):
        paths.write_atomic(target, b'new')
    assert target.read_bytes() == b'old'
    assert [p.name for p in tmp_path.iterdir()] == ['file.bin']


def test_parse_values_reads_numbers_and_names():
    assert parse_values('gender=1,age=0.25, outfit = male_casualsuit01,') == {
        'gender': 1.0,
        'age': 0.25,
        'outfit': 'male_casualsuit01',
    }
    assert parse_values('') == {}


@pytest.mark.skipif(paths.sys.platform == 'win32', reason='POSIX permission bits')
def test_write_atomic_makes_a_file_with_the_permissions_a_new_file_gets(tmp_path):
    ordinary = tmp_path / 'ordinary'
    ordinary.write_bytes(b'x')
    written = paths.write_atomic(tmp_path / 'written', b'x')
    assert written.stat().st_mode == ordinary.stat().st_mode
