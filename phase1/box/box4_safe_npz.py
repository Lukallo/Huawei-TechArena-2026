"""Load an .npz whose members may include numpy OBJECT arrays (e.g. rowid strings) without np.load(allow_pickle=True):
object members are unpickled with a whitelist that only allows numpy's array-reconstruction classes, so a downloaded
file cannot run code. Non-object members load normally. Object string arrays are returned as fixed-width unicode ('U').
  from box4_safe_npz import load_npz; d = load_npz(path)   # dict name -> ndarray
"""
import io
import pickle
import zipfile

import numpy as np
from numpy.lib import format as npf

_OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
       ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar")}


class _Strict(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _OK:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def load_npz(path):
    out = {}
    with zipfile.ZipFile(path) as zf:
        for member in zf.namelist():
            key = member[:-4] if member.endswith(".npy") else member
            with zf.open(member) as f:
                b = io.BytesIO(f.read())
            ver = npf.read_magic(b)
            shape, fortran, dtype = npf._read_array_header(b, ver)
            if dtype.hasobject:
                arr = _Strict(b).load()
                assert isinstance(arr, np.ndarray) and arr.shape == tuple(shape), member
                assert all(isinstance(x, str) for x in arr.ravel()[:1000]), f"{member}: not strings"
                arr = arr.astype("U")
            else:
                b.seek(0); arr = np.load(b, allow_pickle=False)
            out[key] = arr
    return out
