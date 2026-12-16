"""
Test pystack3d 'intensity_rescaling_current' process step, using synthetic
images with Fibics-like metadata (beam current stored in the XML tag 51023)
"""
import numpy as np
import pytest
from tifffile import imwrite, imread

from pystack3d import Stack3d

CURRENTS = [1.0, 1.0, 1.2, 1.5, 1.5, 1.1, 1.0, 1.3, 1.4, 1.4, 1.2, 1.0]
COEF = 100  # gray level per unit of current
XML = ('<?xml version="1.0" encoding="iso-8859-1"?>\n'
       '<Root><BeamInfo><item name="Ext I">{} nA</item></BeamInfo></Root>')
TOML = ('channels = ["."]\nhistory = []\nind_min = 0\nind_max = 99999\n'
        '[intensity_rescaling_current]\n')


def make_stack(dirname, currents, with_metadata=True):
    """ Write a stack whose mean gray level grows linearly with the current """
    rng = np.random.default_rng(0)
    pattern = rng.integers(1000, 2000, (20, 30)).astype(np.uint16)
    extratags = []
    for k, current in enumerate(currents):
        if with_metadata:
            extratags = [(51023, 's', 0, XML.format(current), True)]
        img = pattern + np.uint16(round(COEF * current))
        imwrite(dirname / f"slice_{k:03d}.tif", img, extratags=extratags)
    (dirname / 'params.toml').write_text(TOML)
    return pattern


def run(dirname, nproc):
    stack = Stack3d(dirname)
    stack.eval('intensity_rescaling_current', nproc=nproc, serial=False,
               show_pbar=False)
    return sorted((dirname / 'process' / 'intensity_rescaling_current'
                   ).glob('*.tif'))


@pytest.mark.parametrize("nproc", [1, 2, 3])
def test_current_dependency_is_removed(tmp_path, nproc):
    """ After rescaling, all the slices share the gray level obtained at the
        minimum current """
    pattern = make_stack(tmp_path, CURRENTS)
    fnames = run(tmp_path, nproc)

    assert len(fnames) == len(CURRENTS)
    expected = pattern.mean() + COEF * min(CURRENTS)
    for fname in fnames:
        assert imread(fname).mean() == pytest.approx(expected, abs=1)

    outputs = tmp_path / 'process' / 'intensity_rescaling_current' / 'outputs'
    assert np.load(outputs / 'currents.npy') == pytest.approx(CURRENTS)
    assert (outputs / 'currents.png').exists()
    assert (outputs / 'deltas.png').exists()


def test_slices_selection_with_ind_min(tmp_path):
    """ The coefficient must be evaluated on the selected slices only """
    ind_min = 4
    pattern = make_stack(tmp_path, CURRENTS)
    (tmp_path / 'params.toml').write_text(
        TOML.replace('ind_min = 0', f'ind_min = {ind_min}'))
    fnames = run(tmp_path, nproc=2)

    assert len(fnames) == len(CURRENTS) - ind_min
    expected = pattern.mean() + COEF * min(CURRENTS[ind_min:])
    for fname in fnames:
        assert imread(fname).mean() == pytest.approx(expected, abs=1)


def test_constant_current_leaves_images_unchanged(tmp_path):
    make_stack(tmp_path, [1.2] * 6)
    fnames = run(tmp_path, nproc=2)

    inputs = sorted(tmp_path.glob('slice_*.tif'))
    for fname_in, fname_out in zip(inputs, fnames):
        assert np.array_equal(imread(fname_in), imread(fname_out))


def test_missing_metadata_raises_explicit_error(tmp_path):
    make_stack(tmp_path, CURRENTS, with_metadata=False)
    with pytest.raises(IOError, match="Fibics metadata"):
        run(tmp_path, nproc=1)
