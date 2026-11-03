"""R45 (b): posterior-predictive (PP) taste columns as an mg_head.py lineage (LIN=pp), so the standard column files
mg_head_pp_{val|final}_c{day}.npz are written per cutoff and joined by any mg_head head / family exactly like L1 / L14.

  MG_ADAPTERS=mg_r45_adapters STEP=cols LIN=pp HMODE=val DAY=<d> PP_TPL='box/work/r45/r45_{mode}_c{c}.npz' CACHE=... PRE=... CD=... \
      python mg_head.py
PP_TPL: path template with {c} (the cutoff timestamp) and {mode} (val | final): the mg_r45_langevin_real.py output fitted
at that cutoff (final-mode files must be fitted with the eval histories appended, as for the other lineages).
Columns (prefix pp_): ts = mean_s u_s.v_s, lme = log mean_s exp(b u_s.v_s) / b, sh = mean_s within-slate softmax share of
b u_s.v_s, sd = sd_s of u_s.v_s (b = the chain's fitted beta). Rows = the requested events' 10 rows each (M.ev_rows).
Leak: the samples at cutoff c use data < c only (mg_r45_langevin_real.py), and the scored events are >= c (mg_head asserts).
"""
import os
import numpy as np


def register(H):
    class PP(H.ModuleAdapter):
        module, prefix = "mg_l1_sals", "pp_"        # data arrays only (MODE=lib), incl. the eval append in final mode

        def cfg(self):
            return "pp:" + os.environ["PP_TPL"]

        def columns(self, cut, evs):
            M = self.mod
            path = os.environ["PP_TPL"].format(c=int(cut), mode=H.HMODE)
            z = np.load(path); assert int(z["cut"]) == int(cut), f"{path}: samples fitted at {int(z['cut'])}, not {cut}"
            Us, Vs = z["U"], z["V"]; b = float(z["params"][0]); S = len(Us)
            rows = M.ev_rows[evs].ravel().astype(np.int64); u = M.r_user[rows].astype(np.int64); i = M.r_item[rows].astype(np.int64)
            E = np.empty((S, len(rows)), np.float32); sh = np.zeros(len(rows))
            for k in range(S):
                t = np.einsum("nd,nd->n", Us[k][u].astype(np.float32), Vs[k][i].astype(np.float32)); E[k] = t
                e = np.exp(b * (t.reshape(-1, 10) - t.reshape(-1, 10).max(1, keepdims=True))); sh += (e / e.sum(1, keepdims=True)).ravel()
            m = (b * E).max(0); lme = (m + np.log(np.exp(b * E - m).mean(0))) / b
            X = np.c_[E.mean(0), lme, sh / S, E.std(0)].astype(np.float32)
            return X, ["ts", "lme", "sh", "sd"], rows

    H.ADAPTERS["pp"] = PP
