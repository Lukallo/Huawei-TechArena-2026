# event-centred / event-mean / event-max-of-others versions of a column (va, d6 from g2 legs)
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import g2
src = sys.argv[1]; L = g2.legs(); out = {}
for leg in ("va", "d6"):
    ev = L[leg][2]; c = np.load(src.replace("{m}", leg)).astype(float)
    u, inv = np.unique(ev, return_inverse=True); n = np.bincount(inv); m = np.bincount(inv, weights=c) / n
    mx = np.full(len(u), -1e9); np.maximum.at(mx, inv, c)
    out[leg] = dict(cen=c - m[inv], emean=m[inv], emax=mx[inv])
for k in ("cen", "emean", "emax"):
    np.savez(f"evc_{leg}.npz") if False else None
for leg in ("va", "d6"): np.savez(f"evc_{leg}.npz", **out[leg])
