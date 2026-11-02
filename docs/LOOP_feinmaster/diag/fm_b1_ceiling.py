"""fm-bomb-1 H2 diagnostic: how far is the blend from the simulator's own noise ceiling?
Fit the MNL temperature beta on high-evidence val events (u_hat from clicks < C4, v = sphfit C4), then simulate the
replica (users/items uniform on S^7, random slates, MNL + no-click) to get the oracle within-event / global AUC and the
plug-in AUC with K user clicks / M item clicks.  Labels used only as targets (pool y_va) / to build u_hat (< C4)."""
import sys, time
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + "")); sys.path.insert(0, (_FMR + "/docs/LOOP_feinmaster/diag"))
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score as AUC
from fm_d3_common import load_a1, say, T0, DAY, within_auc
ROOT = (_FMR + ""); C = T0 + 4 * DAY; NU, NI = 54456, 50000
T = np.load(f"{ROOT}/data/train.npz"); T = {k: T[k] for k in T.files}
V = np.load(f"{ROOT}/data/sphfit_c1737676800_k24_lw.npy").astype(np.float64)
y, ri, blend, s0 = load_a1()
r_ts = T["e_ts"][T["r_ev"]]; tu, ti = T["r_user"][ri].astype(np.int64), T["r_item"][ri].astype(np.int64)
m = (r_ts < C) & (T["r_click"] == 1)
hu = np.repeat(T["e_user"].astype(np.int64), np.diff(T["h_off"])); hm = T["h_ts"] < C
TM = T0 - 30 * DAY; MUL = np.int64(1 << 20)
tsm = (np.r_[r_ts[m], T["h_ts"][hm]] - TM) // 60
key = np.unique(np.r_[T["r_user"][m].astype(np.int64) * NI + T["r_item"][m], hu[hm] * NI + T["h_item"][hm]] * MUL + tsm)
ku = key // (NI * MUL); kit = (key % (NI * MUL)) // MUL
ncl = np.bincount(ku, minlength=NU); Su = np.zeros((NU, 8)); np.add.at(Su, ku, V[kit]); U = Su / (np.linalg.norm(Su, axis=1, keepdims=True) + 1e-9)
icl = np.bincount(kit, minlength=NI)
cos = (U[tu] * V[ti]).sum(1).reshape(-1, 10); Y = y.reshape(-1, 10); hc = Y.sum(1) == 1
uc = ncl[tu].reshape(-1, 10)[:, 0]; ic = icl[ti].reshape(-1, 10)
say("within-AUC(u.v) all", within_auc(cos.ravel(), y), "blend", within_auc(blend, y), "A1", within_auc(s0, y))


def fit_beta(cs, yy, mask):
    """conditional logit beta over sub-slates given by mask (clicked item must be in mask)."""
    def nll(b):
        z = b * cs; z = np.where(mask, z, -1e9)
        z = z - z.max(1, keepdims=True); lse = np.log(np.exp(z).sum(1))
        return -(z[yy == 1] - lse).sum()
    return minimize_scalar(nll, bounds=(0.1, 30), method="bounded").x


for umin, imin in ((0, 0), (10, 0), (20, 0), (20, 20), (30, 30), (30, 50)):
    sel = hc & (uc >= umin) & ((ic >= imin).sum(1) >= 2)
    mk = ic[sel] >= imin
    ok = (mk & (Y[sel] == 1)).any(1)
    b = fit_beta(cos[sel][ok], Y[sel][ok], mk[ok])
    print(f"  user>={umin:2d} item>={imin:2d}: events {ok.sum():6d}  beta_hat {b:.2f}")

# no-click: logistic of has-click on max cos (for the user's propensity), just descriptive
mx = cos.max(1); print("  has-click rate by max cos decile:", [round(float(hc[(mx >= a) & (mx < b)].mean()), 3) for a, b in zip(np.quantile(mx, np.r_[0:1:0.1]), np.quantile(mx, np.r_[0.1:1.01:0.1]))])

# ---- replica
rng = np.random.default_rng(0)
def sphere(n):
    x = rng.standard_normal((n, 8)); return x / np.linalg.norm(x, axis=1, keepdims=True)
def replica(beta, nE=200000, K=None, M=None, b0=None):
    u = sphere(nE); v = sphere(nE * 10).reshape(nE, 10, 8)
    s = beta * np.einsum("ed,ekd->ek", u, v)
    if b0 is None:  # choose no-click utility so that 63% of events have a click
        lo, hi = -10, 10
        for _ in range(40):
            mid = (lo + hi) / 2; pa = 1 - 1 / (1 + np.exp(s - mid).sum(1)); 
            if pa.mean() > 0.629: lo = mid
            else: hi = mid
        b0 = mid
    ez = np.exp(np.c_[np.full(nE, b0), s]); p = ez / ez.sum(1, keepdims=True)
    cum = p.cumsum(1); r = rng.random(nE); ch = (cum < r[:, None]).sum(1)   # 0 = no click
    yy = np.zeros((nE, 10)); yy[np.arange(nE)[ch > 0], ch[ch > 0] - 1] = 1
    # plug-in estimates: u_hat from K clicks on random items with MNL-ish noise ~ take K items clicked under the same model
    def est_user(K):
        if K is None: return u
        c = sphere(nE * K * 10).reshape(nE, K, 10, 8)
        sc = beta * np.einsum("ed,ekjd->ekj", u, c); pr = np.exp(sc); pr /= pr.sum(2, keepdims=True)
        pick = (pr.cumsum(2) < rng.random((nE, K, 1))).sum(2).clip(max=9)
        uh = np.take_along_axis(c, pick[..., None, None].repeat(8, 3), 2)[:, :, 0].sum(1)
        return uh / np.linalg.norm(uh, axis=1, keepdims=True)
    def est_items(M):
        if M is None: return v
        # item vector from M clicks: clickers are users uniform, clicking i vs 9 random others; approximate clicker direction
        c = sphere(nE * 10 * M).reshape(nE, 10, M, 8); others = sphere(nE * 10 * M * 9).reshape(nE, 10, M, 9, 8)
        # accept-reject proxy: weight each candidate user by P(click item | slate of item + 9 random)
        si = beta * np.einsum("ekd,ekmd->ekm", v, c); so = beta * np.einsum("ekmd,ekmjd->ekmj", c, others)
        w = np.exp(si) / (np.exp(si) + np.exp(so).sum(3) + np.exp(b0))
        vh = (c * w[..., None]).sum(2) - 0.0 * c.mean(2)
        return vh / np.linalg.norm(vh, axis=-1, keepdims=True)
    uh = est_user(K); vh = est_items(M)
    sh = np.einsum("ed,ekd->ek", uh, vh)
    return b0, AUC(yy.ravel(), sh.ravel()), within_auc(sh.ravel(), yy.ravel()), yy.mean(), (yy.sum(1) == 1).mean()

for beta in (3.0, 4.0, 5.0, 6.0, 8.0):
    b0, g, w, cr, hr = replica(beta)
    print(f"  replica beta {beta:.1f}: no-click util {b0:+.2f}  ORACLE global AUC {g:.4f} within {w:.4f}  click rate {cr:.4f} has-click {hr:.3f}")
B = 5.0
for K, M in ((13, None), (30, None), (None, 12), (None, 30), (13, 12), (30, 30)):
    b0, g, w, cr, hr = replica(B, nE=int(_os.environ.get("NE_PLUG", "60000")), K=K, M=M)  # local rerun: NE_PLUG=15000 (60000 OOM at 13.32 GB on M=30)
    print(f"  replica beta {B}: K={K} user clicks, M={M} item clicks (weighted-mean plug-in): global {g:.4f} within {w:.4f}")
