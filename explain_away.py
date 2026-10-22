"""Exact user gradient: beta * (v_clicked - sum over ALL shown items p_k v_k), i.e. clicks weighted (1 - p)."""
import numpy as np
from sklearn.metrics import roc_auc_score
exec(open("pskip_exp.py", encoding="utf-8").read().split('print("--- probability-weighted skips')[0])
print("--- explaining-away (click discount) ---", flush=True)
# current v16 rule: subtract p-weighted SKIPPED items only
evaluate(beta * (Qsum - Qp), "v16: skips weighted by p")
# exact gradient on logged slates: also subtract p * v for the clicked item itself
clk = ry == 1
Qc = np.zeros_like(Qsum); np.add.at(Qc, ru[clk], Vs[ri[clk]] * pk[clk, None].astype(np.float32))
for lam in (0.5, 1.0):
    evaluate(beta * (Qsum - Qp - lam * Qc), f"+ clicked items discounted by {lam} x p")
# history-click discount: repeat clicks (item already clicked before by the user) count less
uik = X.lu.astype(np.int64) * P.NI + X.li
order = np.lexsort((X.lt, uik)); first = np.r_[True, uik[order][1:] != uik[order][:-1]]
rep_click = np.zeros(len(uik), bool); rep_click[order] = ~first
for wrep in (0.5, 0.0):
    wts = np.where(rep_click, wrep, 1.0).astype(np.float32)
    Qw = np.zeros_like(Qsum); np.add.at(Qw, X.lu, Vs[X.li] * wts[:, None])
    evaluate(beta * (Qw - Qp), f"repeat history clicks weighted {wrep}")
