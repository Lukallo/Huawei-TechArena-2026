import numpy as np, gym.spaces.box as _B
_orig = _B.Box.__init__
def _init(self, low, high, shape=None, dtype=np.float32, seed=None):
    if shape is not None: shape = tuple(int(s) for s in shape)
    _orig(self, low, high, shape, dtype, seed)
_B.Box.__init__ = _init
