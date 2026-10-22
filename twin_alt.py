"""Alternating user/item estimation under the full slate MNL (with outside option) on the twin, scored against truth."""
import numpy as np
exec(open("twin_diag.py", encoding="utf-8").read().split("Ve_al = ")[0])
beta = float(tr["params"][0]); cu0 = float(np.median(tr["cu"])); F32 = np.float32
Ve0 = (Ve @ Rot).astype(F32)                         # start: our pipeline's estimate, aligned to truth
o = np.argsort(T["r_ev"], kind="stable"); Call = T["r_item"][o].reshape(-1, 10); Yall = T["r_click"][o].reshape(-1, 10)
evtr = np.where(T["e_ts"] < c)[0]; eu = T["e_user"][evtr]; Ce = Call[evtr]; Ye = Yall[evtr].astype(F32)
def users_from(V):
    Qa = np.zeros((NU, 8), F32); np.add.at(Qa, lu, V[li]); Qa /= np.maximum(nc, 1)
    Qb = np.zeros((NU, 8), F32); np.add.at(Qb, su, V[si]); Qb /= np.maximum(ns, 1)
    U = Qa - 0.8 * (ns / (ns + 50)) * Qb
    return U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9)
def item_cos(V):
    Uo, _, Wo = np.linalg.svd(V.T @ Vt); cv = np.einsum("ij,ij->i", V @ (Uo @ Wo), Vt); return np.median(cv), np.median(cv[icl < 15])
def report(V, U, tag):
    a, r = item_cos(V); q = np.einsum("ij,ij->i", U, Ut)[nc[:, 0] > 0]
    print(f"{tag:28s} item cos {a:.4f} (rare {r:.4f})  user cos {np.median(q):.4f}  within {within(U, V):.4f}", flush=True)
V = Ve0.copy(); U = users_from(V); report(V, U, "start (our pipeline)")
for lr in (0.03, 0.01):
    V = Ve0.copy()
    for it_ in range(1, 5):
        U = users_from(V)
        z = beta * np.einsum("ed,ekd->ek", U[eu], V[Ce]); mx = np.maximum(z.max(1), cu0)
        ez = np.exp(z - mx[:, None]); p = ez / (ez.sum(1) + np.exp(cu0 - mx))[:, None]
        g = beta * (Ye - p)[:, :, None] * U[eu][:, None, :]            # d loglik / d v_j for every shown item
        G = np.zeros_like(V)
        for dd in range(8): G[:, dd] = np.bincount(Ce.ravel(), weights=g[:, :, dd].ravel(), minlength=NI)
        n_imp = np.bincount(Ce.ravel(), minlength=NI)[:, None].astype(F32)
        G -= (G * V).sum(1, keepdims=True) * V                         # project onto the sphere's tangent plane
        V = V + lr * G / np.sqrt(n_imp + 1.0)
        V = (V / np.linalg.norm(V, axis=1, keepdims=True)).astype(F32)
        report(V, users_from(V), f"alternating iter {it_} (lr {lr})")
