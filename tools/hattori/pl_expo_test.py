# 服部:露出(表示)方策の Plackett–Luce(PL)検定。
# 使い方:python -I tools/hattori/pl_expo_test.py <data_dir> [item_vec.npy]
#   <data_dir> に train.npz / eval.npz(convert.py の出力)。item_vec.npy は任意((n_items, d) のアイテムベクトル、C7 か C4 の推定値)。
# 何をするか:
#   (0) 各イベントの 10 候補を「固定のアイテム重み w_i で非復元抽出する PL」(OBP の linear_behavior_policy と同型:文脈項が消える)と仮定。
#       候補数 50,000 に対して 10 個なので、PL の最尤推定は露出頻度 p_i = n_i / Σn にほぼ一致する(非復元補正は 1e-3 未満、下で確認)。
#   (1) 同じ p_i・同じイベント数・同じユーザー割当で PL スレートを模擬し、観測と比べる:
#       (a) スレート内ペア共起:相異なるペア数、5 回以上共起するペア数、共起回数の最大値、共起の分散比(観測/模擬)
#       (b) ユーザー内の再表示率(同じユーザーに同じアイテムが別イベントで再び出る割合)
#       (c) ユーザーごとの露出の集中度:そのユーザーの表示アイテムの p_i の平均の log(人気寄りかどうか)の分散
#   (2) 時間帯(e_tb)・平日/週末(e_dt)ごとの p_i の均質性(カイ二乗の観測/模擬比)
#   (3) log p_i とアイテムの CTR(平滑化)・クリック数・(任意)アイテムベクトルとの相関
# 出力は標準出力のみ(TSV 風)。乱数 seed 固定。メモリ約 4 GB、4 コアで数分。
import sys, numpy as np

D = sys.argv[1]
VEC = sys.argv[2] if len(sys.argv) > 2 else None
rng = np.random.default_rng(0)
tr = np.load(f"{D}/train.npz"); ev = np.load(f"{D}/eval.npz")

def slates(z):
    r_ev = z["r_ev"]; it = z["r_item"]
    assert len(it) % 10 == 0
    b = r_ev.reshape(-1, 10); assert (b == b[:, :1]).all(), "rows are not in blocks of 10 per event"
    return b[:, 0], it.reshape(-1, 10)

e_tr, S_tr = slates(tr); e_ev, S_ev = slates(ev)
U_tr = tr["e_user"][e_tr]; U_ev = ev["e_user"][e_ev]
TB = tr["e_tb"][e_tr]; DT = tr["e_dt"][e_tr]
C_tr = tr["r_click"].reshape(-1, 10)
NI = int(max(S_tr.max(), S_ev.max())) + 1
S = np.vstack([S_tr, S_ev]); U = np.concatenate([U_tr, U_ev]); N = len(S)
print(f"events {N} (train {len(S_tr)}, eval {len(S_ev)}), items {NI}, users {len(np.unique(U))}")

# ---- (0) PL weights ----
n_i = np.bincount(S.ravel(), minlength=NI).astype(float)
p = n_i / n_i.sum()
print(f"max p_i {p.max():.2e} (10*max p = {10*p.max():.4f}: without-replacement correction negligible if << 1)")
print(f"exposure count per item: min {n_i.min():.0f} median {np.median(n_i):.0f} max {n_i.max():.0f}; "
      f"CV {n_i.std()/n_i.mean():.3f} (Poisson-uniform CV would be {1/np.sqrt(n_i.mean()):.3f})")

def sim_slates(pv, n, k=10):
    """PL without replacement, approximated by drawing with replacement and rejecting duplicates."""
    out = np.empty((n, k), dtype=np.int64); cdf = np.cumsum(pv); cdf /= cdf[-1]
    todo = np.arange(n)
    while len(todo):
        d = np.searchsorted(cdf, rng.random((len(todo), k + 4)))
        s = np.sort(d[:, :k], 1); dup = (s[:, 1:] == s[:, :-1]).any(1)
        out[todo[~dup]] = d[~dup, :k]
        todo = todo[dup]
    return out

def pair_stats(Sx):
    s = np.sort(Sx, 1).astype(np.int64)
    a, b = np.triu_indices(10, 1)
    key = (s[:, a] * NI + s[:, b]).ravel()
    _, cnt = np.unique(key, return_counts=True)
    return dict(n_pairs=len(key), distinct=len(cnt), ge5=int((cnt >= 5).sum()), ge10=int((cnt >= 10).sum()),
                max=int(cnt.max()), var_over_mean=float(cnt.var() / cnt.mean()), mean=float(cnt.mean()))

def reshow(Sx, Ux):
    o = np.argsort(Ux, kind="stable"); uu = np.repeat(Ux[o], 10); ii = Sx[o].ravel().astype(np.int64)
    key = uu.astype(np.int64) * NI + ii
    _, cnt = np.unique(key, return_counts=True)
    return float((cnt - 1).sum() / len(key))

def user_pop_var(Sx, Ux):
    lp = np.log(p[Sx]).mean(1)
    su = np.bincount(Ux, lp); nu = np.bincount(Ux); m = nu >= 5
    mu = su[m] / nu[m]
    # the between-user variance of mean log p_i, users with >= 5 events
    return float(mu.var()), int(m.sum())

Sim = sim_slates(p, N)
print("\n# (1a) within-slate pair co-occurrence: observed vs PL simulation (same p, same N)")
po, ps = pair_stats(S), pair_stats(Sim)
for k in po: print(f"{k}\tobs {po[k]:.6g}\tsim {ps[k]:.6g}\tratio {po[k]/max(ps[k],1e-12):.3f}")
print("\n# (1b) within-user re-show rate (same user, same item, another event)")
ro, rs = reshow(S, U), reshow(Sim, U)
print(f"reshow\tobs {ro:.5f}\tsim {rs:.5f}\tratio {ro/rs:.2f}")
print("\n# (1c) between-user variance of the mean log p_i of shown items (users with >= 5 events)")
vo, nu5 = user_pop_var(S, U); vs, _ = user_pop_var(Sim, U)
print(f"var\tobs {vo:.5f}\tsim {vs:.5f}\tratio {vo/vs:.2f}\t(users {nu5})")

print("\n# (2) homogeneity of p_i across time band / weekday (train events): chi2 obs / chi2 sim")
Sim_tr = Sim[:len(S_tr)]
for name, g in (("time_band e_tb", TB), ("weekday e_dt", DT)):
    def chi2(Sx):
        tot = np.bincount(Sx.ravel(), minlength=NI).astype(float); c = 0.0
        for v in np.unique(g):
            cnt = np.bincount(Sx[g == v].ravel(), minlength=NI).astype(float)
            e = tot * (g == v).sum() / len(g); m = e > 0
            c += ((cnt[m] - e[m]) ** 2 / e[m]).sum()
        return c
    co, cs = chi2(S_tr), chi2(Sim_tr)
    print(f"{name}\tgroups {len(np.unique(g))}\tchi2 obs {co:.4g}\tsim {cs:.4g}\tratio {co/cs:.3f}")

print("\n# (3) correlation of log p_i with item click quantities (train)")
clk = np.bincount(S_tr.ravel(), C_tr.ravel().astype(float), minlength=NI)
shw = np.bincount(S_tr.ravel(), minlength=NI).astype(float)
pr = clk.sum() / shw.sum(); a = 20.0
ctr = (clk + a * pr) / (shw + a)
hist = np.bincount(tr["h_item"], minlength=NI).astype(float)
lp = np.log(p)
def sp(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y)); return np.corrcoef(rx, ry)[0, 1]
print(f"spearman(log p, smoothed CTR)\t{sp(lp, ctr):+.4f}")
print(f"pearson (log p, logit CTR)\t{np.corrcoef(lp, np.log(ctr/(1-ctr)))[0,1]:+.4f}")
print(f"spearman(log p, train clicks)\t{sp(lp, clk):+.4f}")
print(f"spearman(log p, history clicks incl. warm-up)\t{sp(lp, hist):+.4f}")
# null for CTR correlation: a smoothed CTR estimated with more showings is less shrunk, which creates a mechanical link; report it
ctr_sim = (np.bincount(Sim_tr.ravel(), (rng.random(Sim_tr.size) < pr).astype(float), minlength=NI) + a * pr) / (
    np.bincount(Sim_tr.ravel(), minlength=NI) + a)
print(f"null: spearman(log p, smoothed CTR) when clicks are iid Bernoulli({pr:.3f})\t{sp(lp, ctr_sim):+.4f}")
if VEC:
    V = np.load(VEC).astype(float); assert V.shape[0] == NI
    nv = np.linalg.norm(V, axis=1)
    print(f"spearman(log p, |v_i|)\t{sp(lp, nv):+.4f}")
    # direction: regress log p on the vector components
    X = np.c_[np.ones(NI), V]; b, *_ = np.linalg.lstsq(X, lp, rcond=None)
    r2 = 1 - ((lp - X @ b) ** 2).sum() / ((lp - lp.mean()) ** 2).sum()
    print(f"R^2(log p ~ v_i linear)\t{r2:.4f}")
    # mean user taste direction proxy: mean of clicked item vectors
    m = (V * clk[:, None]).sum(0); m /= np.linalg.norm(m)
    print(f"spearman(log p, <v_i, mean clicked direction>)\t{sp(lp, V @ m):+.4f}")
print("\nDONE")
