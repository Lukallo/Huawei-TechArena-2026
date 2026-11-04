import numpy as np
T0=1737936000-7*86400
def rows(VD):
    """(train row idx, base score, y) for validation at VD (4: pool order, 6: box5_d6 order)."""
    if VD==4:
        z=np.load('data/r8/pool_r6_rg.npz'); return z['va_rowidx'], np.load('data/r8/box2_PROBE_P5_va.npy').astype(float), z['y_va']
    return np.load('data/r8/d6/box5_d6_rows.npy'), np.load('data/r8/d6/box5_d6_base_va.npy').astype(float), np.load('data/r8/d6/box5_d6_y.npy')
