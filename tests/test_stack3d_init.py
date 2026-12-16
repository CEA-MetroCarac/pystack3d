"""
Test the Stack3d initialization from a .toml file (pathname or dirname)
"""
from pathlib import Path

import pytest

from pystack3d import Stack3d

TOML = 'channels = ["."]\nhistory = []\nind_min = 0\nind_max = 99999\n'


def write_toml(dirname, extra=""):
    fname = dirname / "params.toml"
    fname.write_text(extra + TOML)
    return fname


@pytest.mark.parametrize("as_str", [False, True])
def test_toml_pathname_without_project_dir(tmp_path, as_str):
    """ Without 'project_dir', the .toml file location is the project dir """
    fname = write_toml(tmp_path)
    stack = Stack3d(str(fname) if as_str else fname)

    assert stack.project_dir == tmp_path
    assert isinstance(stack.fname_toml, Path)  # required to save the history


def test_toml_pathname_with_project_dir(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    fname = write_toml(tmp_path, extra=f'project_dir = "{data.as_posix()}"\n')
    stack = Stack3d(str(fname))

    assert stack.project_dir == data


@pytest.mark.parametrize("key", ["dirname", "input_dirname"])
def test_toml_pathname_with_deprecated_keys(tmp_path, key):
    data = tmp_path / "data"
    data.mkdir()
    fname = write_toml(tmp_path, extra=f'{key} = "{data.as_posix()}"\n')

    with pytest.warns(DeprecationWarning, match=key):
        stack = Stack3d(fname)

    assert stack.project_dir == data
