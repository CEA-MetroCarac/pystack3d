"""
Functions related to the intensity rescaling processing from current (Fibics
metadata)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from tifffile import TiffFile

from pystack3d.utils import outputs_saving
from pystack3d.utils_metadata_fibics import currents_from_metadata
from pystack3d.utils_multiprocessing import (collect_shared_array_parts,
                                             get_complete_shared_array)


def init_args(params, shape):
    """
    Initialize arguments related to the current processing
    ('intensity_rescaling_current') and return a specific array to share
    (currents, then deltas)

    Parameters
    ----------
    params: dict
        Dictionary related to the current process.
        See the related documentation for more details.
    shape: tuple of 3 int
        Shape of the stack to process

    Returns
    -------
    tmp: numpy.ndarray(nslices)
        Array shared between the workers (currents, then intensity shifts)
    """
    # full list of the slices to process, required to evaluate the coefficient
    # linking the gray level to the current whatever the workers partition
    params['fnames_full'] = list(params['fnames'])
    return np.zeros(shape[0])


def intensity_rescaling_current(fnames=None, inds_partition=None,
                                queue_incr=None, output_dirname=None,
                                fnames_full=None):
    """
    Function for image intensity rescaling from the beam current values
    stored in the Fibics metadata of the .tif files

    Parameters
    ----------
    fnames: list of pathlib.Path, optional
        List of '.tif' filenames to process
    inds_partition: list of ints, optional
        List of indexes to be considered by the global var SHARED_ARRAY when
        working in multiprocessing
    queue_incr: multiprocessing.Queue, optional
        Queue passed to the function to interact with the progress bar
    output_dirname: str, optional
        Directory pathname for process results saving
    fnames_full: list of pathlib.Path, optional
        List of all the '.tif' filenames of the stack (all the workers
        partitions together). Set by 'init_args'
    """
    pid_0 = inds_partition[0] == 0  # first thread

    # extract currents from fibics metadata
    try:
        currents = currents_from_metadata(fnames)
    except (KeyError, IndexError, AttributeError) as exc:
        msg = "'intensity_rescaling_current' requires Fibics metadata " \
              "(beam current 'Ext I') in the .tif files"
        raise IOError(msg) from exc

    # array sharing and saving between multiproc
    kmin, kmax = inds_partition[0], inds_partition[-1]
    collect_shared_array_parts(currents, kmin, kmax)
    currents = np.array(get_complete_shared_array())  # (detached) copy
    if pid_0:
        np.save(output_dirname / 'outputs' / 'currents.npy', currents)

    # calculate the growth rate 'gray' / 'current' (coef) from the maximum
    # current jump between 2 consecutive slices
    jumps = np.abs(np.diff(currents))
    ind_max = int(np.argmax(jumps))
    if jumps[ind_max] == 0:  # constant current: nothing to rescale
        coef = 0.
    else:
        with TiffFile(fnames_full[ind_max]) as tiff:
            img0 = tiff.asarray()
        with TiffFile(fnames_full[ind_max + 1]) as tiff:
            img1 = tiff.asarray()
        delta_img = np.abs(np.mean(img0) - np.mean(img1))
        coef = delta_img / jumps[ind_max]

    # normalize the image intensity considering ref. current as the minimum one
    current_ref = np.min(currents)

    stats, deltas = [], []
    for k, fname in enumerate(fnames):
        with TiffFile(fname) as tiff:
            img = tiff.asarray()
        current = currents[k + inds_partition[0]]
        delta = (current - current_ref) * coef
        img_res = img - delta
        outputs_saving(output_dirname, fname, img, img_res, stats)
        deltas.append(delta)
        queue_incr.put(1)

    queue_incr.put('finished')

    # deltas and stats sharing and saving
    collect_shared_array_parts(deltas, kmin, kmax)
    deltas = get_complete_shared_array()
    collect_shared_array_parts(stats, kmin, kmax, key='stats')
    stats = get_complete_shared_array(key='stats')
    if pid_0:
        np.save(output_dirname / 'outputs' / 'deltas.npy', deltas)
        np.save(output_dirname / 'outputs' / 'stats.npy', stats)


def plot(output_dirname):
    """ Plot the specific data related to the current process """

    dirname = output_dirname / 'outputs'
    if not (os.path.exists(dirname / 'currents.npy')
            and os.path.exists(dirname / 'deltas.npy')):
        return

    data = {'currents': (np.load(dirname / 'currents.npy'), "Currents"),
            'deltas': (np.load(dirname / 'deltas.npy'), "Deltas")}

    for name, (values, ylabel) in data.items():
        fig, ax = plt.subplots()
        fig.canvas.manager.set_window_title(f'intensity_rescaling_current ({name})')
        ax.plot(values)
        ax.set_xlabel("# Frames")
        ax.set_ylabel(ylabel)
        plt.savefig(dirname / f'{name}.png')
        plt.close(fig)
