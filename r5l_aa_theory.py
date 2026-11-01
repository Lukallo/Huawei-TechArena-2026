#!/usr/bin/env python3
"""Q0 step 3: calibrate a binormal blend-gain model on our own VAL_DAY=4 family pairs, then predict the board gain
of rank-blending ACTOR-ALCHEMIST at w in {0.3, 0.5, 0.65} under several assumptions about their board AUC.

Binormal model: each scorer is a probit-of-rank score with class separation d = sqrt(2)*Phi^-1(AUC) and
within-class correlation r between scorers. Blend separation
  d_b(w) = (w*d_a + (1-w)*d_u) / sqrt(w^2 + (1-w)^2 + 2w(1-w)r).
r is estimated from the Spearman correlation over all rows (eval rows for AA vs ours).
"""
import numpy as np
from scipy.stats import norm, rankdata, spearmanr
from sklearn.metrics import roc_auc_score

src = open("team_greedy.py", encoding="utf-8").read()
exec(src[:src.index("def caruana")])            # fams, names, Xva (rank columns), y
pr = lambda r: norm.ppf(np.clip(r, 1e-6, 1 - 1e-6))
team = np.load("data/aa/team_va.npy")


def dsep(a): return np.sqrt(2) * norm.ppf(a)


def pred_auc(a_u, a_a, r, w):
    du, da = dsep(a_u), dsep(a_a)
    db = (w * da + (1 - w) * du) / np.sqrt(w * w + (1 - w) ** 2 + 2 * w * (1 - w) * r)
    return norm.cdf(db / np.sqrt(2))


def within_r(a, b, yy):
    # within-class Pearson of probit ranks, averaged over the two classes (what the binormal model needs)
    za, zb = pr(rankdata(a) / (len(a) + 1)), pr(rankdata(b) / (len(b) + 1))
    return np.mean([np.corrcoef(za[yy == c], zb[yy == c])[0, 1] for c in (0, 1)])


rng = np.random.default_rng(0)
sub = rng.random(len(y)) < 0.5                     # keep it light: half the rows for the correlation estimate
base = {"team": team, "tsf_k20": Xva[:, names.index("tsf_k20")]}
pairs = [("team", n) for n in ("tsf_k20", "warm_k12", "warm_k14", "L_sf_k24", "mnl_tsf_k20_seed1", "L_lw_k14",
                               "warm_k24", "L_mnlsf_k24")] + \
        [("tsf_k20", n) for n in ("warm_k12", "warm_k14", "mnl_tsf_k20_seed1", "L_sf_k24", "L_lw_k14", "L_mnlsf_k24")]
print(f"{'pair':34s} AUC_u    AUC_b    rho_all  r_within  best_w  actual_gain  binormal_gain(r_within)  binormal(rho_all)")
rows = []
for bn, n in pairs:
    if n not in names:
        continue
    pu = base[bn]; pb = Xva[:, names.index(n)]
    au, ab = roc_auc_score(y, pu), roc_auc_score(y, pb)
    rho = spearmanr(pu[sub], pb[sub]).correlation; rw = within_r(pu[sub], pb[sub], y[sub])
    ru, rb = rankdata(pu) / len(pu), rankdata(pb) / len(pb)
    ws = np.linspace(0, 1, 21)
    gains = [roc_auc_score(y, (1 - w) * ru + w * rb) for w in ws]
    bw = ws[int(np.argmax(gains))]; act = max(gains) - max(au, ab)
    pw = max(pred_auc(au, ab, rw, w) for w in ws) - max(au, ab)
    pw2 = max(pred_auc(au, ab, rho, w) for w in ws) - max(au, ab)
    # bonus over the linear AUC interpolation, summed over interior w: actual vs binormal(r_within)
    lin = (1 - ws) * au + ws * ab
    b_act = (np.array(gains) - lin)[1:-1].sum(); b_pr = (np.array([pred_auc(au, ab, rw, w) for w in ws]) - lin)[1:-1].sum()
    rows.append((rho, rw, b_act, b_pr, pw2))
    print(f"{bn + ' + ' + n:34s} {au:.5f}  {ab:.5f}  {rho:.4f}   {rw:.4f}    {bw:.2f}    {act:+.5f}      {pw:+.5f}                  {pw2:+.5f}")
R = np.array(rows)
k_w = R[:, 2].sum() / R[:, 3].sum()
print(f"calibration (actual / binormal bonus over linear interpolation, all pairs): {k_w:.2f}; per pair "
      f"{np.round(R[:, 2] / R[:, 3], 2)}")
# relation between rho_all and r_within on our pairs, to map AA's eval Spearman to a within-class r
sl = np.polyfit(R[:, 0], R[:, 1], 1)
print(f"r_within ~= {sl[0]:.3f}*rho_all + {sl[1]:+.3f}")

# AA on eval
aa = np.load("data/aa/aa_ev.npy"); us = np.load("data/aa/team_ev.npy")
rho_aa = spearmanr(aa, us).correlation; r_aa = np.polyval(sl, rho_aa)
print(f"\nAA vs our team on eval: Spearman {rho_aa:.4f} -> within-class r estimate {r_aa:.4f}")
board = 0.827633
print(f"predicted board AUC of rank blend (1-w)*ours + w*AA, calibrated by {k_w:.2f}:")
print("AA board      w=0.15    w=0.30    w=0.50    w=0.65   best w")
lines = []
for a_a in (0.8235, 0.8245, 0.8260, 0.8276, 0.8290, 0.8310, 0.8330):
    out = []
    for w in (0.15, 0.3, 0.5, 0.65):
        raw = pred_auc(board, a_a, r_aa, w); ref = max(board, a_a) if False else (1 - w) * board + w * a_a
        out.append(ref + k_w * (raw - ref))       # calibrate the diversity bonus over the linear interpolation
    ws = np.linspace(0, 1, 101)
    bw = ws[int(np.argmax([pred_auc(board, a_a, r_aa, w) for w in ws]))]
    line = f"{a_a:.4f}     " + "  ".join(f"{v:.5f}" for v in out) + f"   {bw:.2f}"
    print(line); lines.append(line)
open("data/aa/theory.txt", "w").write("\n".join(lines) + "\n")
