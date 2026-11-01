# Discoverer round 7: estimators. Production ft (softmax_ft.finetune on the twin) and a torch port of sphere_fit.py
# with switches for the lab candidates. Imported by r7_lab*.py.
from r7_common import *
import torch
from softmax_ft import finetune

torch.set_num_threads(int(os.environ.get('N_THREADS', 4)))
W = load_world(); PR = dict(np.load(PREP)); EVD = dict(np.load(EVF))
eu, ets, C, Y, REP = W['eu'], W['ets'], W['C'], W['Y'], W['rep'].astype(np.float32)
pre_cl = W['cl_t'] < C4; CU, CI, CT = W['cl_u'][pre_cl], W['cl_i'][pre_cl], W['cl_t'][pre_cl]
H = PR['H']; IMP = PR['imp']
PRE_EV = np.flatnonzero(ets < C4); HAS = Y.any(1); CPOS = np.where(HAS, Y.argmax(1), -1)


def run_ft(warm_w=0.5, seed=0, epochs=8, init=None, tag=None, k=14):
    """Production fine-tune at C4 on the twin (clicked pre-C4 events, history-mean query, + warm pseudo-events)."""
    tag = tag or f'w{warm_w:g}_s{seed}_e{epochs}_k{k}'
    path = f'{TW_DIR}/r7_ft_{tag}.npy'
    if os.path.exists(path):
        return np.load(path)
    Vn = PR['Vn'] if (init is None and k == 14) else (init if init is not None else svd_init(CU, CI, k=k))
    tr = PRE_EV[HAS[PRE_EV]]
    cand, cpos, Hev, wt = C[tr], CPOS[tr], H[tr], None
    if warm_w > 0:
        Cw, Hw, _ = warm_events(CU, CI, CT, IMP, seed=seed)
        cand = np.concatenate([cand, Cw]); Hev = np.concatenate([Hev, Hw]); cpos = np.r_[cpos, np.zeros(len(Cw), cpos.dtype)]
        wt = np.r_[np.ones(len(tr), F32), np.full(len(Cw), warm_w, F32)]
    V, b = finetune(Vn, cand.astype(np.int64), cpos, Hev, epochs=epochs, log=lambda *a: None, wt=wt, seed=seed)
    np.save(path, V); return V


tt = torch.as_tensor


class SphFit:
    """sphere_fit.py on the twin. Options (all default = production --lr 0.001 --dev random --patience 3 --epochs 40,
    warm_w 0.5, noclick on):
      expo: None | 'est' | 'true'   exposure term a*lpi + b*e.(f-m_g) in the candidate utility (learned a, b)
      cu: 0/1                       outside option c0 + c1*logit(user pre-C4 has-click rate)
      prior: float                  prior * mean(1 - v.v0)  (vMF pull to the start vectors)
      prior_w: 'flat' | 'count'     per-item prior weight (count: k0/(k0 + n_i), heavier for rare items)
      wskip: float                  weight of the Rocchio skip term is learned (alpha); this scales skip evidence in loss
      lr, epochs, patience, warm_w, noclick, batch, seed, beta_fix
    """
    def __init__(self, V0, **o):
        self.o = dict(expo=None, cu=0, prior=0.0, prior_w='flat', k0=20.0, lr=0.001, epochs=40, patience=3, warm_w=0.5,
                      noclick=1, batch=20000, seed=0, beta_fix=0.0, swa=0, dev='random', ufix=None, temper=0.0)
        self.o.update(o); o = self.o
        self.rng = np.random.default_rng(o['seed']); torch.manual_seed(o['seed'])
        self.V0 = unit(V0.astype(np.float32)).astype(np.float32)
        sk = ~Y[PRE_EV]; self.su = np.repeat(eu[PRE_EV], 10).reshape(-1, 10)[sk]; self.si = C[PRE_EV][sk]
        self.ncl = np.bincount(CU, minlength=NU).astype(np.float32); self.nsk = np.bincount(self.su, minlength=NU).astype(np.float32)
        dm = np.random.default_rng(1).random(len(PRE_EV)) < 0.15
        self.tr_ev, self.dv_ev = PRE_EV[~dm], PRE_EV[dm]
        if not o['noclick']:
            self.tr_ev = self.tr_ev[HAS[self.tr_ev]]
        wm = CT < T0; self.w_u, self.w_i = CU[wm], CI[wm]
        self.w_c = np.c_[self.w_i, self.rng.choice(NI, size=(len(self.w_i), 9), p=IMP / IMP.sum())]
        # exposure columns per (event, slot) for every pre-C4 event, and for warm pseudo-slates
        if o['expo']:
            if o['expo'] == 'true':
                TR = np.load(f'{TW_DIR}/truth.npz'); Eu, G, mg, lab, LPI = TR['E'], TR['G'], TR['mg'], TR['lab'], TR['LPI']
            else:
                Eu, G, mg, lab, LPI = EVD['E4'], EVD['G4'], EVD['m4'], EVD['lab4'], EVD['lpi_all']
            lb = np.maximum(lab, 0)
            def cols(u, Cm):
                g = lb[Cm]; w_ = np.einsum('bd,bkd->bk', Eu[u], G[Cm]) - np.einsum('bd,bkd->bk', Eu[u], mg[g])
                return np.stack([LPI[u[:, None], g], w_], 2).astype(np.float32)
            self.X_ev = np.zeros((len(eu), 10, 2), np.float32); self.X_ev[PRE_EV] = cols(eu[PRE_EV], C[PRE_EV])
            self.X_w = cols(self.w_u, self.w_c)
        if o['cu']:
            nev = np.bincount(eu[PRE_EV], minlength=NU).astype(float); nh = np.bincount(eu[PRE_EV], weights=HAS[PRE_EV], minlength=NU)
            r = (nh + 5 * nh.sum() / nev.sum()) / (nev + 5); self.zu = tt(np.log(r / (1 - r)).astype(np.float32) - float(np.log(r / (1 - r)).mean()))
        self.V = torch.nn.Parameter(tt(self.V0.copy())); self.V0_t = tt(self.V0)
        self.beta = torch.nn.Parameter(torch.tensor(o['beta_fix'] or 4.0), requires_grad=o['beta_fix'] <= 0)
        self.gam = torch.nn.Parameter(torch.tensor(0.3)); self.c0 = torch.nn.Parameter(torch.tensor(1.0))
        self.c1 = torch.nn.Parameter(torch.tensor(0.0)); self.alpha = torch.nn.Parameter(torch.tensor(0.8))
        self.ab = torch.nn.Parameter(torch.tensor([0.0, 0.0]))
        self.opt_v = torch.optim.Adam([self.V], lr=o['lr'])
        self.opt_s = torch.optim.Adam([self.beta, self.gam, self.c0, self.c1, self.alpha, self.ab], lr=0.01)
        cnt = np.bincount(C[PRE_EV].ravel(), minlength=NI).astype(np.float32)
        self.pw = tt(o['k0'] / (o['k0'] + cnt) if o['prior_w'] == 'count' else np.ones(NI, np.float32))
        self.cu_t, self.ci_t, self.su_t, self.si_t = tt(CU), tt(CI), tt(self.su), tt(self.si)
        self.ncl_t, self.nsk_t = tt(self.ncl), tt(self.nsk)

    def sums(self):
        V = self.V
        return torch.zeros(NU, 8).index_add_(0, self.cu_t, V[self.ci_t]), torch.zeros(NU, 8).index_add_(0, self.su_t, V[self.si_t])

    def user_q(self, Q, S, u, own_click, own_sk):
        V = self.V; n = self.ncl_t[u] - (own_click >= 0).float()
        qc = (Q[u] - torch.where((own_click >= 0)[:, None], V[own_click.clamp(min=0)], torch.zeros(1, 8))) / n.clamp(min=1)[:, None]
        m = (own_sk >= 0).float(); ns = self.nsk_t[u] - m.sum(1)
        qs = (S[u] - (V[own_sk.clamp(min=0)] * m[:, :, None]).sum(1)) / ns.clamp(min=1)[:, None]
        return qc - self.alpha * (ns / (ns + 50))[:, None] * qs

    def logged_loss(self, Q, S, ev):
        V = self.V; u = tt(eu[ev]); Cm = tt(C[ev]); cp = tt(CPOS[ev])
        own_click = torch.where(cp >= 0, Cm[torch.arange(len(ev)), cp.clamp(min=0)], torch.full_like(cp, -1))
        own_sk = torch.where(tt(~Y[ev]), Cm, torch.full_like(Cm, -1))
        if self.o['ufix'] is not None:
            q = tt(self.o['ufix'][eu[ev]])
        else:
            q = self.user_q(Q, S, u, own_click, own_sk)
        z = self.beta * torch.einsum('bd,bkd->bk', q, V[Cm]) + self.gam * tt(REP[ev])
        if self.o['expo']:
            z = z + (tt(self.X_ev[ev]) * self.ab).sum(2)
        nc = self.c0 + (self.c1 * self.zu[u] if self.o['cu'] else 0.0)
        z = torch.cat([z, (nc * torch.ones(len(z))).reshape(-1, 1)], 1)
        tgt = torch.where(cp >= 0, cp, torch.full_like(cp, 10))
        return torch.nn.functional.cross_entropy(z, tgt)

    def warm_loss(self, Q, S, idx):
        V = self.V; u = tt(self.w_u[idx]); Cm = tt(self.w_c[idx])
        if self.o['ufix'] is not None:
            q = tt(self.o['ufix'][self.w_u[idx]])
        else:
            q = self.user_q(Q, S, u, Cm[:, 0], torch.full_like(Cm, -1))
        z = self.beta * torch.einsum('bd,bkd->bk', q, V[Cm])
        if self.o['expo']:
            z = z + (tt(self.X_w[idx]) * self.ab).sum(2)
        return torch.nn.functional.cross_entropy(z, torch.zeros(len(z), dtype=torch.long))

    def fit(self, cb=None):
        o = self.o; best, bad, bestV = np.inf, 0, self.V.detach().clone(); nW, nL = len(self.w_u), len(self.tr_ev); hist = []
        swaV = None
        for ep in range(o['epochs']):
            pl = self.rng.permutation(nL); pw = self.rng.permutation(nW)
            steps = int(np.ceil((nL + nW) / o['batch'])); bl, bw = int(np.ceil(nL / steps)), int(np.ceil(nW / steps))
            for s in range(steps):
                Q, S = self.sums()
                loss = self.logged_loss(Q, S, self.tr_ev[pl[s * bl:(s + 1) * bl]])
                if o['warm_w'] > 0:
                    loss = loss + o['warm_w'] * (nW / nL) * self.warm_loss(Q, S, pw[s * bw:(s + 1) * bw])
                if o['prior'] > 0:
                    loss = loss + o['prior'] * (self.pw * (1 - (self.V * self.V0_t).sum(1))).mean()
                self.opt_v.zero_grad(); self.opt_s.zero_grad(); loss.backward(); self.opt_v.step(); self.opt_s.step()
                with torch.no_grad():
                    self.V /= self.V.norm(dim=1, keepdim=True).clamp(min=1e-9)
            with torch.no_grad():
                Q, S = self.sums(); dl = float(self.logged_loss(Q, S, self.dv_ev))
            candV = self.V.detach().clone()
            if o['swa'] and ep + 1 >= o['swa']:
                n_ = ep + 2 - o['swa']; swaV = candV if swaV is None else swaV + (candV - swaV) / n_
                candV = swaV / swaV.norm(dim=1, keepdim=True).clamp(min=1e-9)
            hist.append(dl)
            extra = cb(candV.numpy()) if cb else ''
            log(f'   ep {ep + 1:2d} dev {dl:.5f} beta {float(self.beta):.2f} gam {float(self.gam):.2f} c0 {float(self.c0):.2f} '
                f'c1 {float(self.c1):.2f} alpha {float(self.alpha):.2f} ab {self.ab.detach().numpy().round(3)} {extra}')
            if dl < best - 1e-5:
                best, bad, bestV = dl, 0, candV
            else:
                bad += 1
                if bad >= o['patience']:
                    break
        self.best_dev = best
        return bestV.numpy()
