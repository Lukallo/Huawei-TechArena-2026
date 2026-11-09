#!/usr/bin/env python3
"""Put the older level-1 families into l2stack.py's format (issue #23 pt2).

ChoiceNet (cn_val_<tag>.npy: 11 logits per event; cn_ev_<tag>.npz: rowid, logp) and FreshMF (fm_val.npy, fm_ev.npz)
become data/l1/<name>_va.npy (aligned with the VAL_DAY=4 cache, ovn_Rva order) and data/l1/<name>_ev.npy (aligned
with data/final_Rev.npy). Pairs come from run_choicenet2.sh / run_slowstart_subs.sh.

  python pt2_l1prep.py
"""
import numpy as np

D = "data"
R = np.load(f"{D}/ovn_Rva.npy")
for pre in ("pt2wb_", "pt2b_"):
    try:
        assert (np.load(f"{D}/{pre}Rva.npy") == R).all(), f"{pre}Rva differs from ovn_Rva"
    except FileNotFoundError:
        pass
Ev = np.load(f"{D}/eval.npz")
ev_rowid = Ev["r_rowid"][np.load(f"{D}/final_Rev.npy")]
pos = {r: i for i, r in enumerate(ev_rowid)}


def to_ev(z):
    out = np.full(len(ev_rowid), np.nan)
    out[[pos[r] for r in z["rowid"]]] = z["logp"]
    assert np.isfinite(out).all()
    return out


pairs = {"cn_ft": ("cn_val_ft_p10_k1.npy", "cn_ev_final_ft.npz"),
         "cn_svd16": ("cn_val_svd16_reg.npy", "cn_ev_final_svd16.npz")}
for name, (va, ev) in pairs.items():
    L = np.load(f"{D}/{va}")
    np.save(f"{D}/l1/{name}_va.npy", (L - np.logaddexp.reduce(L, 1, keepdims=True))[:, :10].ravel())
    np.save(f"{D}/l1/{name}_ev.npy", to_ev(np.load(f"{D}/{ev}")))
np.save(f"{D}/l1/freshmf_va.npy", np.load(f"{D}/fm_val.npy"))
np.save(f"{D}/l1/freshmf_ev.npy", to_ev(np.load(f"{D}/fm_ev.npz")))
print("wrote data/l1/{cn_ft,cn_svd16,freshmf}_{va,ev}.npy")
