#!/usr/bin/env python3
"""服部 J6x(jules J6 の拡張、jules_cl.py のコピー + 2 つのスイッチ。両方 0 なら J6 と同じ乱数・同じ出力):
  W_NC=w   (拡張 1)不クリックのイベントも 11 択の条件付きロジットの尤度で u の証拠に使う(いまは捨てている、約 37 %)。
           11 択:P(j | u) = e^{z_j} / (e^{c_u} + Σ_k e^{z_k})、P(none | u) = e^{c_u} / (e^{c_u} + Σ_k e^{z_k})、z_k = β_u u·v_k。
           log P(j|11) = [z_j − lse(z)] + log σ(lse(z) − c_u) なので、J6 の 10 択の尤度に
             クリックあり:+ w · log σ(lse(z) − c_u)、クリックなし:+ w · log σ(c_u − lse(z))
           を足すだけ(w は尤度の重み、1 = 完全な 11 択、0 = J6)。c_u はユーザーの不クリック率から置く(プラグイン):
             r_u = (n_none_u + 9·0.37) / (n_ev_u + 9)、c_u = logit(r_u) + mean_{u のイベント} lse(β̄_u μ_u·v)(提案分布の中心で)。
           出力(イベント内の予測取り分)は 10 候補の softmax のままなので c_u は消え、効くのは u の事後だけ。
  TAU=t    (拡張 2)β_u を推定する:log β_u ~ N(log β̄_u, t²)、β̄_u = B·exp(BUA·z(log1p n))(= J6 の決定的な β_u)を事前の中心に。
           IS の各サンプルで (u_k, β_k) を同時に引く(β は事前分布から引くので、重み = 尤度 × u の事前 / u の提案)。
           予測取り分 = Σ_k w_k softmax(β_k u_k·v)。t は周辺尤度で選べる:出力の lml_rel(= ユーザー平均の log mean_k exp(ll − lq)、
           同じ SEED なら t の間で比較可能、ラベル不要)が最大の t。候補 t ∈ {0.25, 0.4, 0.6}、K は 192 を推奨。
  パス:DATA(train/eval.npz の dir)、JOINT_VA / JOINT_EV、OUTD、POOL、D6ROWS を環境変数で上書き可(既定は jules の環境)。
  MAXU=n   動作確認用:評価側のユーザーを先頭 n 人に制限。
--- 以下は元の J6 の説明 ---
jules J6: user posterior predictive under a CONDITIONAL-LOGIT (within-slate) likelihood: only events with >= 1 click, each click a
softmax choice over its 10-item slate (no outside option), warm-up clicks as + LW * beta_u u.v (as f24). V = joint-MAP b14 (fixed),
vMF IS posterior around the joint-MAP u, per-user beta_u = B exp(BUA z(log1p n)). Predictive share s_i = E_w softmax(beta_u u.v)_i over the
row's slate. Columns: jcl_<tag>: std(log s) (pure within-event by construction up to the log-sum term) and the demeaned version."""
import os, time, numpy as np, torch
t0 = time.time(); say = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
torch.set_num_threads(int(os.environ.get('NT', 4))); SEED = int(os.environ.get('SEED', 0)); rng = np.random.default_rng(SEED)
T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000; MODE = os.environ.get('MODE', 'va'); CUT = T0 + {'va': 4, 'ev': 7, 'd6': 6}[MODE] * DAY
JOINT = os.environ.get('JOINT_VA', '/home/user/work/in/wolfin_joint_b14_c4.npz') if MODE in ('va', 'd6') else os.environ.get('JOINT_EV', '/home/user/work/in/wolfin_joint_ev_b14_c7.npz')
B = float(os.environ.get('BETA', 14)); BUA = float(os.environ.get('BUA', 0)); K = int(os.environ.get('K', 96)); KS = float(os.environ.get('KS', 0.7)); LW = float(os.environ.get('LW', 1))
OUTD = os.environ.get('OUTD', '/home/user/work/jout'); DD = os.environ.get('DATA', '/home/user/cdev/data')
W_NC = float(os.environ.get('W_NC', 0)); TAU = float(os.environ.get('TAU', 0)); MAXU = int(os.environ.get('MAXU', 0)); rng2 = np.random.default_rng(1000 + SEED)
T = np.load(f'{DD}/train.npz'); T = {k: T[k] for k in T.files}; o = np.argsort(T['r_ev'], kind='stable')
cand = T['r_item'][o].reshape(-1, 10).astype(np.int64); yev = T['r_click'][o].reshape(-1, 10)
pe_all = np.flatnonzero(T['e_ts'] < CUT); nev = np.bincount(T['e_user'][pe_all].astype(np.int64), minlength=NU)
pe = pe_all[yev[pe_all].sum(1) > 0]
eu_np = T['e_user'][pe].astype(np.int64); so = np.argsort(eu_np, kind='stable'); pe = pe[so]; eu_np = eu_np[so]; eoff = np.searchsorted(eu_np, np.arange(NU + 1))
Ce = torch.from_numpy(cand[pe]); Ye = torch.from_numpy(yev[pe].astype(np.float32))
ALPHA = float(os.environ.get('ALPHA', 0))
def cdm_of(Sx, Vx):
    X = Vx[Sx]; sm = np.einsum('nid,njd->nij', X, X); o_ = ~np.eye(10, dtype=bool); c = (sm * o_).sum(2) / 9; c = c - c.mean(1, keepdims=True); return c / 0.0779
_V0 = np.load(JOINT)['V']; _V0 = _V0 / np.linalg.norm(_V0, axis=1, keepdims=True).clip(1e-12)
AC = torch.from_numpy((ALPHA * cdm_of(cand[pe], _V0)).astype(np.float32)) if ALPHA else torch.zeros(len(pe), 10)
REPPOP = int(os.environ.get('REPPOP', 0)); PRED11 = int(os.environ.get('PRED11', 0))
if REPPOP:
    _hev = np.repeat(np.arange(len(T['h_off']) - 1), np.diff(T['h_off'])); _hk = np.unique(_hev.astype(np.int64) * NI + T['h_item'])
    REP_e = np.isin(pe[:, None].astype(np.int64) * NI + cand[pe], _hk).astype(np.float32)
    _pre = T['e_ts'][T['r_ev']] < CUT; _clk = np.bincount(T['r_item'][_pre & (T['r_click'] == 1)], minlength=NI).astype(np.float64); LPm, LPs = np.log1p(_clk).mean(), np.log1p(_clk).std()
    LP = ((np.log1p(_clk) - LPm) / LPs).astype(np.float32); LP_e = LP[cand[pe]]
hu = np.repeat(T['e_user'].astype(np.int64), np.diff(T['h_off'])); m = T['h_ts'] < T0
key = lambda u, i, ts: (u.astype(np.int64) * NI + i) * (1 << 22) + (ts - T0 + 30 * DAY) // 60
k = np.unique(key(hu[m], T['h_item'][m], T['h_ts'][m]))
if MODE == 'ev':
    E = np.load(f'{DD}/eval.npz'); E = {kk: E[kk] for kk in E.files}
    xu = np.repeat(E['e_user'].astype(np.int64), np.diff(E['h_off'])); xts = np.repeat(E['e_ts'], np.diff(E['h_off'])); mm = E['h_ts'] < xts
    ke = np.unique(key(xu[mm], E['h_item'][mm], E['h_ts'][mm]))
    c1 = T['r_click'] == 1; kl = np.unique(key(T['r_user'][c1], T['r_item'][c1], T['e_ts'][T['r_ev'][c1]]))
    k = np.union1d(k, np.setdiff1d(ke, np.union1d(k, kl)))
wu = k // (NI * (1 << 22)); wi = (k // (1 << 22)) % NI
Z = np.load(JOINT); V = torch.from_numpy(Z['V']).float(); V = V / V.norm(dim=1, keepdim=True).clamp(min=1e-9); U = Z['U']
Sw = torch.zeros(NU, 8).index_add_(0, torch.from_numpy(wu), V[torch.from_numpy(wi)])
nobs = nev + np.bincount(wu, minlength=NU); _ze = np.log1p(nobs); _ze = (_ze - _ze.mean()) / _ze.std(); Bu = (B * np.exp(BUA * _ze)).astype(np.float32)
mu = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9); nod = np.linalg.norm(U, axis=1) < 1e-6; mu[nod] = rng.standard_normal((nod.sum(), 8)); mu /= np.linalg.norm(mu, axis=1, keepdims=True)
mu_t = torch.from_numpy(mu.astype(np.float32)); Bt = torch.from_numpy(Bu)
say(f'mode {MODE} B {B} BUA {BUA}: clicked events {len(pe):,}, warm-ups {len(k):,}')
# Laplace kappa under the CL likelihood
eu = torch.from_numpy(eu_np); be = Bt[eu]; Vc = V[Ce]; z = be[:, None] * torch.einsum('ed,ekd->ek', mu_t[eu], Vc); p = torch.softmax(z, 1); ny = Ye.sum(1)
mvec = (p[:, :, None] * Vc).sum(1)
g = torch.zeros(NU, 8).index_add_(0, eu, be[:, None] * ((Ye[:, :, None] * Vc).sum(1) - ny[:, None] * mvec)) + LW * Bt[:, None] * Sw
trH = torch.zeros(NU).index_add_(0, eu, be ** 2 * ny * ((p * (Vc ** 2).sum(2)).sum(1) - (mvec ** 2).sum(1)))
kap = np.clip(((g * mu_t).sum(1) + trH / 8).numpy(), 0.5, 4000) * KS; del z, p, Vc, mvec
say(f'kappa median {np.median(kap):.1f}')
if REPPOP:   # fit (gamma, delta) of the CL utility z = beta_u mu.v + gamma rep + delta lp by Newton, taste at the plug-in mu
    z0 = (Bt[eu][:, None] * torch.einsum('ed,ekd->ek', mu_t[eu], V[Ce])).double(); Fx = torch.stack([torch.from_numpy(REP_e), torch.from_numpy(LP_e)], 2).double(); th = torch.zeros(2, dtype=torch.float64); Yd = Ye.double(); nyd = Yd.sum(1)
    for _ in range(12):
        pz = torch.softmax(z0 + (Fx * th).sum(2), 1); mf = (pz[:, :, None] * Fx).sum(1)
        gr = ((Yd[:, :, None] * Fx).sum(1) - nyd[:, None] * mf).sum(0)
        H = -(nyd[:, None, None] * (torch.einsum('ek,eki,ekj->eij', pz, Fx, Fx) - mf[:, :, None] * mf[:, None, :])).sum(0)
        th = th - torch.linalg.solve(H, gr)
    GAM, DEL = float(th[0]), float(th[1]); say(f'REPPOP fitted gamma (repeat) {GAM:.3f}, delta (log clicks, std) {DEL:.3f}')
    AC = AC + torch.from_numpy((GAM * REP_e + DEL * LP_e).astype(np.float32))
if W_NC:   # 拡張 1:不クリックのイベントと c_u
    pn = pe_all[yev[pe_all].sum(1) == 0]; nu_np = T['e_user'][pn].astype(np.int64); so2 = np.argsort(nu_np, kind='stable'); pn = pn[so2]; nu_np = nu_np[so2]
    noff = np.searchsorted(nu_np, np.arange(NU + 1)); Cn = torch.from_numpy(cand[pn])
    nn_u = np.bincount(nu_np, minlength=NU); r_u = (nn_u + 9 * 0.37) / (nev + 9)
    lse_c = torch.logsumexp(Bt[eu][:, None] * torch.einsum('ed,ekd->ek', mu_t[eu], V[Ce]), 1)
    lse_n = torch.logsumexp(Bt[torch.from_numpy(nu_np)][:, None] * torch.einsum('ed,ekd->ek', mu_t[torch.from_numpy(nu_np)], V[Cn]), 1)
    Lbar = (torch.zeros(NU).index_add_(0, eu, lse_c).index_add_(0, torch.from_numpy(nu_np), lse_n) / torch.from_numpy(np.maximum(nev, 1)).float()).numpy()
    cu_np = (np.log(r_u / (1 - r_u)) + Lbar).astype(np.float32); cu_t = torch.from_numpy(cu_np)
    say(f'W_NC {W_NC}: no-click events {len(pn):,}; c_u median {np.median(cu_np[nev > 0]):.2f}')
def vmf(mu_b, kap_b, n):
    d = 8; mm = len(kap_b); kk = np.repeat(kap_b, n); bq = (-2 * kk + np.sqrt(4 * kk ** 2 + (d - 1) ** 2)) / (d - 1)
    x0 = (1 - bq) / (1 + bq); c0 = kk * x0 + (d - 1) * np.log(1 - x0 ** 2); w = np.empty(len(kk)); todo = np.arange(len(kk))
    while len(todo):
        zb = rng.beta((d - 1) / 2, (d - 1) / 2, len(todo)); ww = (1 - (1 + bq[todo]) * zb) / (1 - (1 - bq[todo]) * zb)
        acc = kk[todo] * ww + (d - 1) * np.log(1 - x0[todo] * ww) - c0[todo] >= np.log(rng.random(len(todo))); w[todo[acc]] = ww[acc]; todo = todo[~acc]
    M = np.repeat(mu_b, n, 0); v = rng.standard_normal((len(kk), d)); v -= (v * M).sum(1, keepdims=True) * M; v /= np.linalg.norm(v, axis=1, keepdims=True)
    return (w[:, None] * M + np.sqrt(np.clip(1 - w ** 2, 0, None))[:, None] * v).reshape(mm, n, d).astype(np.float32)
if MODE in ('va', 'd6'):
    PZ = np.load(os.environ.get('POOL', '/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')); ri = PZ['va_rowidx'] if MODE == 'va' else np.load(os.environ.get('D6ROWS', '/home/user/work/d6/magpie_d6_rows.npy')); y = PZ['y_va'] if MODE == 'va' else T['r_click'][ri]
    vu = T['r_user'][ri].astype(np.int64); vi = T['r_item'][ri].astype(np.int64)
else:
    vu = E['r_user'].astype(np.int64); vi = E['r_item'].astype(np.int64)
assert (vu.reshape(-1, 10) == vu.reshape(-1, 10)[:, :1]).all(), 'rows not in event blocks of 10'
eu_v = vu[::10]; Vv = V[torch.from_numpy(vi.reshape(-1, 10))]; share = np.zeros((len(eu_v), 10), np.float64); plug = np.zeros_like(share); p11 = np.zeros_like(share); emax = np.zeros(len(eu_v)); ecos = np.zeros_like(share); esm = np.zeros(len(eu_v))
ev_order = np.argsort(eu_v, kind='stable')
users = np.unique(eu_v)
if MAXU: users = users[:MAXU]
lml = []
for s0 in range(0, len(users), 3000):
    us = users[s0:s0 + 3000]; S = torch.from_numpy(vmf(mu[us], kap[us], K)); loc = np.full(NU, -1); loc[us] = np.arange(len(us))
    ev = np.concatenate([np.arange(eoff[u], eoff[u + 1]) for u in us]); lu = torch.from_numpy(loc[eu_np[ev]]); bu = Bt[torch.from_numpy(us)]
    bk = bu[:, None] * (torch.from_numpy(np.exp(TAU * rng2.standard_normal((len(us), K))).astype(np.float32)) if TAU else torch.ones(len(us), K))   # 拡張 2:(user, draw) ごとの β
    zz = bk[lu][:, :, None] * torch.einsum('ekd,eid->eki', S[lu], V[Ce[ev]]) + AC[ev][:, None, :]
    lsz = torch.logsumexp(zz, 2)
    lle = (Ye[ev][:, None, :] * zz).sum(2) - Ye[ev].sum(1)[:, None] * lsz
    if W_NC:
        lle = lle + W_NC * torch.nn.functional.logsigmoid(lsz - cu_t[torch.from_numpy(eu_np[ev])][:, None])
    ll = torch.zeros(len(us), K).index_add_(0, lu, lle) + LW * bk * torch.einsum('nkd,nd->nk', S, Sw[us])
    if W_NC:
        evn = np.concatenate([np.arange(noff[u], noff[u + 1]) for u in us]).astype(np.int64)
        if len(evn):
            ln_ = torch.from_numpy(loc[nu_np[evn]]); zn = bk[ln_][:, :, None] * torch.einsum('ekd,eid->eki', S[ln_], V[Cn[evn]])
            ll = ll.index_add_(0, ln_, W_NC * torch.nn.functional.logsigmoid(cu_t[torch.from_numpy(nu_np[evn])][:, None] - torch.logsumexp(zn, 2)))
    lq = torch.from_numpy(kap[us].astype(np.float32))[:, None] * torch.einsum('nkd,nd->nk', S, mu_t[us])
    lw = ll - lq; mx = lw.max(1, keepdim=True).values; lml.append((mx.squeeze(1) + torch.log(torch.exp(lw - mx).mean(1))).numpy())
    lw = lw - mx; w = torch.exp(lw); w = w / w.sum(1, keepdim=True)
    vr = np.flatnonzero(np.isin(eu_v, us)); lv = torch.from_numpy(loc[eu_v[vr]])
    zv = bk[lv][:, :, None] * torch.einsum('nkd,nid->nki', S[lv], Vv[vr])
    share[vr] = (w[lv][:, :, None] * torch.softmax(zv, 2)).sum(1).numpy()
    if PRED11:
        cuv = cu_t[torch.from_numpy(eu_v[vr])][:, None, None].expand(-1, zv.shape[1], 1)
        l11 = torch.logsumexp(torch.cat([zv, cuv], 2), 2); p11[vr] = (w[lv][:, :, None] * torch.exp(zv - l11[:, :, None])).sum(1).numpy()
    cs = zv / bk[lv][:, :, None]; emax[vr] = (w[lv] * cs.max(2).values).sum(1).numpy(); ecos[vr] = (w[lv][:, :, None] * cs).sum(1).numpy()
    esm[vr] = (w[lv] * torch.logsumexp(zv, 2)).sum(1).numpy()
    plug[vr] = torch.softmax(bu[lv][:, None] * torch.einsum('nd,nid->ni', mu_t[torch.from_numpy(eu_v[vr])], Vv[vr]), 1).numpy()
ls = np.log(share + 1e-12); dm = ls - ls.mean(1, keepdims=True)
std = lambda v: ((v - v.mean()) / v.std()).astype(np.float32)
say(f'lml_rel (mean over users of log mean_k exp(ll - lq); compare TAU arms at the same SEED) {np.concatenate(lml).mean():.4f}')
tg = f'b{B:g}' + (f'_bua{BUA:g}' if BUA else '') + ('_rp' if REPPOP else '') + ('_p11' if PRED11 else '') + (f'_nc{W_NC:g}' if W_NC else '') + (f'_tau{TAU:g}' if TAU else '') + (f'_lw{LW:g}' if LW != 1 else '') + (f'_al{ALPHA:g}' if ALPHA else '') + (f'_s{SEED}' if SEED else '')
np.save(f'{OUTD}/jcl_{tg}_{MODE}.npy', std(dm.ravel()));
if PRED11: np.save(f'{OUTD}/jc11raw_{tg}_{MODE}.npy', p11.ravel().astype(np.float32))
np.save(f'{OUTD}/jclraw_{tg}_{MODE}.npy', share.ravel().astype(np.float32))
np.save(f'{OUTD}/jmax_{tg}_{MODE}.npy', std(np.repeat(emax, 10))); np.save(f'{OUTD}/jlse_{tg}_{MODE}.npy', std(np.repeat(esm, 10)))
np.save(f'{OUTD}/jgap_{tg}_{MODE}.npy', std((ecos - emax[:, None]).ravel()))
msg = f'saved jcl_{tg}_{MODE}'
if MODE in ('va', 'd6'):
    from sklearn.metrics import roc_auc_score as AUC
    yy = y.reshape(-1, 10); hc = yy.sum(1) > 0
    def within(sc):
        return np.mean([AUC(yy[i], sc[i]) for i in np.flatnonzero(hc & (yy.sum(1) < 10))[:20000]])
    msg += f'; within-AUC PP {within(share):.5f} plug {within(plug):.5f}'
say(msg)
