"""
Test that a process step failing in a worker raises the error and does not hang
(neither in serial nor in multiprocessing mode, with the progress bar on)
"""
import os
import subprocess
import sys

import numpy as np
import pytest
from tifffile import imwrite

SCRIPT = """
import sys
from pathlib import Path
from pystack3d import Stack3d

nproc = int(sys.argv[2])
Stack3d(Path(sys.argv[1])).eval('cropping', nproc=nproc, serial=False,
                                show_pbar=True)
"""
TOML = ('channels = ["."]\nhistory = []\nind_min = 0\nind_max = 99999\n'
        '[cropping]\narea = [0, 99999, 0, 99999]\n')


@pytest.mark.parametrize("nproc", [1, 2])
def test_failing_step_does_not_hang(tmp_path, nproc):
    for k in range(6):
        imwrite(tmp_path / f"slice_{k:03d}.tif", np.zeros((20, 30), np.uint8))
    (tmp_path / "slice_004.tif").write_bytes(b"corrupted")  # not a .tif file
    (tmp_path / "params.toml").write_text(TOML)

    # a hang would make the process exceed the timeout
    env = {"MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1"}
    result = subprocess.run([sys.executable, "-c", SCRIPT,
                             str(tmp_path), str(nproc)],
                            capture_output=True, text=True, timeout=120,
                            env={**os.environ, **env})

    assert result.returncode != 0
    assert "TiffFileError" in result.stderr
