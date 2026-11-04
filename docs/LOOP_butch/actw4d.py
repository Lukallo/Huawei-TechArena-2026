"""butch: label-free ACTIVITY weights for val. Group = user's #events strictly before the cut (val: C4 on train events; eval: C7 = all train
events, eval users' own eval event excluded). w_event = eval share / val share of its group; rows get their event's weight; mean 1 over rows."""
import numpy as np, sys
T = np.load("/root/w/dl/data_npz/data/train.npz"); Ev = np.load("/root/w/dl/data_npz/data/eval.npz")
vri = np.load("/root/w/repo/adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]
C4, C7 = 1737676800, 1737936000
NU = int(max(T["e_user"].max(), Ev["e_user"].max())) + 1
W4 = 4 * 86400; nv = np.bincount(T["e_user"][(T["e_ts"] < C4) & (T["e_ts"] >= C4 - W4)], minlength=NU)
ne = np.bincount(T["e_user"][(T["e_ts"] < C7) & (T["e_ts"] >= C7 - W4)], minlength=NU)
ev_va = T["r_ev"][vri].reshape(-1, 10)[:, 0]; assert (T["r_ev"][vri].reshape(-1, 10) == ev_va[:, None]).all()
assert (T["e_ts"][ev_va] >= C4).all() and (Ev["e_ts"] >= C7).all()
a_va = nv[T["e_user"][ev_va]]; a_ev = ne[Ev["e_user"]]
for name, edges in (("coarse", [1, 4, 15]), ("fine", [1, 2, 4, 8, 15, 30, 60])):
    gv, ge = np.digitize(a_va, edges), np.digitize(a_ev, edges); K = len(edges) + 1
    sv = np.bincount(gv, minlength=K) / len(gv); se = np.bincount(ge, minlength=K) / len(ge)
    w = (se / sv)[gv]; w = np.repeat(w / w.mean(), 10)
    lab = ["0"] + [f"{a}-{b - 1}" if b - 1 > a else f"{a}" for a, b in zip(edges[:-1], edges[1:])] + [f"{edges[-1]}+"]
    print(name, "groups", lab, "\n  val share", np.round(sv, 4), "\n  eval share", np.round(se, 4), "\n  weight", np.round(se / sv / (se / sv)[gv].mean(), 3),
          f"\n  effective n (events) {len(gv) / np.mean((w[::10]) ** 2):.0f} of {len(gv)}")
    np.save(f"/root/w/butch_actw4d_{name}_va.npy", w.astype(np.float64))
