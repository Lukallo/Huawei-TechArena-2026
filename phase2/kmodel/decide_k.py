"""#94: decide k_model from round-1 labels. See PREREG.md. Estimator as phase2/appeal/decide_r2.py (marsellus).

usage: python phase2/kmodel/decide_k.py INPUT_DIR LABELS k10=preds_k10.csv k20=preds_k20.csv k50=preds_k50.csv
                                        [--base k50] [--json OUT.json]
  INPUT_DIR  the round's input (x_pred.csv; feedback for the cold/warm split)
  LABELS     long CSV event_id,user_id,timestamp,itemID,clicked, or JSONL with displayed_items / clicked_item
  preds      CSV rowid,itemID (run_k.py writes them), one per setting; the name before '=' is the label
Rule (#112, PREREG.md): eligible iff real diff > 2 SE, coverage >= 0.5 AND (real diff - uniform-pick null diff) > 2 SE.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

B = 1000
CHUNK = 100


def load_labels(p):
    p = Path(p)
    if p.suffix in (".jsonl", ".json"):
        ev = pd.read_json(p, lines=True, convert_dates=False, dtype={"event_id": str, "user_id": str})
        lg = ev[["event_id", "user_id", "displayed_items", "clicked_item"]].explode("displayed_items")
        lg = lg.dropna(subset=["displayed_items"]).rename(columns={"displayed_items": "itemID"})
        lg["clicked"] = (lg["itemID"] == lg["clicked_item"]).astype(int)
        lab = lg.drop(columns="clicked_item")
    else:
        lab = pd.read_csv(p, dtype={"event_id": str, "user_id": str, "itemID": str})
    lab["itemID"] = lab["itemID"].astype(str)
    lab["clicked"] = lab["clicked"].fillna(0).astype(int)
    return lab


def item_shares(lab):
    """Clicked events x items: on-slate (once per slate) and click matrices, plus bootstrap share draws."""
    ce = lab.groupby("event_id")["clicked"].max()
    ce = ce[ce == 1].index
    L = lab[lab["event_id"].isin(ce)].groupby(["event_id", "itemID"], as_index=False)["clicked"].max()
    eids = pd.Index(sorted(ce))
    items = pd.Index(sorted(L["itemID"].unique()))
    e = eids.get_indexer(L["event_id"]); i = items.get_indexer(L["itemID"])
    nE, nI = len(eids), len(items)
    on = sp.csr_matrix((np.ones(len(L)), (e, i)), shape=(nE, nI))
    ck = sp.csr_matrix((L["clicked"].to_numpy(float), (e, i)), shape=(nE, nI))
    # #112 null: if the user picked uniformly within the clicked slate, item i's expected clicks are sum 1/|slate|
    # over its clicked slates (|slate| = distinct items; duplicates across teams are merged). Exact expectation of
    # make_null_labels.py, no random draw.
    sz = np.bincount(e, minlength=nE).astype(float)
    nu = sp.csr_matrix((1.0 / sz[e], (e, i)), shape=(nE, nI))
    a0 = np.asarray(on.sum(0)).ravel(); c0 = np.asarray(ck.sum(0)).ravel()
    s_pt = np.where(a0 > 0, c0 / np.maximum(a0, 1e-12), np.nan)
    rng = np.random.default_rng(0)
    draws, nulls = [], []
    for _ in range(B // CHUNK):
        W = sp.csr_matrix(rng.multinomial(nE, np.ones(nE) / nE, size=CHUNK).astype(np.float32))
        a = np.asarray((W @ on).todense()); c = np.asarray((W @ ck).todense()); n = np.asarray((W @ nu).todense())
        draws.append(np.where(a > 0, c / np.maximum(a, 1e-12), np.nan))
        nulls.append(np.where(a > 0, n / np.maximum(a, 1e-12), np.nan))
    return items, s_pt, np.vstack(draws), np.vstack(nulls), nE


def decide(input_dir, labels, preds, base="k50"):
    x = pd.read_csv(Path(input_dir) / "x_pred.csv", dtype={"rowid": str, "user_id": str})
    lab = load_labels(labels)
    items, s_pt, s_bt, n_bt, nE = item_shares(lab)
    sa_bt = s_bt / np.where(n_bt > 0, n_bt, np.nan)            # #112 size-adjusted share: null = 1 for every item
    out = {"clicked_events": int(nE), "items_on_clicked_slates": int(len(items)), "policies": {}}
    fb_users = None
    for f in ("feedback_long.csv", "feedback.jsonl"):
        fp = Path(input_dir) / f
        if fp.exists():
            fb_users = set(pd.read_csv(fp, usecols=["user_id"], dtype=str)["user_id"]) if f.endswith(".csv") else \
                set(pd.read_json(fp, lines=True, convert_dates=False, dtype={"user_id": str})["user_id"])
            break
    cold = x["user_id"].map(lambda u: u not in fb_users).to_numpy() if fb_users is not None else None

    idx, cov, offers = {}, {}, {}
    for name, f in preds.items():
        p = pd.read_csv(f, dtype={"rowid": str, "itemID": str})
        o = x["rowid"].map(dict(zip(p["rowid"], p["itemID"])))
        offers[name] = o
        ii = items.get_indexer(o.fillna(""))
        idx[name] = ii
        cov[name] = (ii >= 0) & ~np.isnan(s_pt[np.maximum(ii, 0)])
    if base not in preds:
        raise SystemExit(f"base {base!r} not among {list(preds)}")

    def draws_for(name, rows=None, M=None):
        ii, cv = idx[name], cov[name]
        if rows is not None:
            ii, cv = ii[rows], cv[rows]
        sb = np.where(cv[None, :], (s_bt if M is None else M)[:, np.maximum(ii, 0)], np.nan)
        return sb

    def value(name, M, fill_):
        sb = draws_for(name, M=M)
        return np.where(np.isnan(sb), fill_[:, None], sb).mean(1)

    fill = np.nanmean(draws_for(base), 1)                      # neutral fill: base policy's covered mean share
    fill_n = np.nanmean(draws_for(base, M=n_bt), 1)            # same fill rule for the null and size-adjusted shares
    fill_a = np.nanmean(draws_for(base, M=sa_bt), 1)
    V, VN, VA = {}, {}, {}
    for name in preds:
        V[name] = value(name, s_bt, fill)
        VN[name] = value(name, n_bt, fill_n)
        VA[name] = value(name, sa_bt, fill_a)
        o = offers[name]
        vc = o.value_counts()
        rec = {"V": round(float(V[name].mean()), 5), "V_se": round(float(V[name].std()), 5),
               "V_null": round(float(VN[name].mean()), 5), "V_size_adjusted": round(float(VA[name].mean()), 5),
               "coverage": round(float(cov[name].mean()), 4), "rows": int(o.notna().sum()),
               "distinct_offers": int(o.nunique()),
               "top_item_share": round(float(vc.iloc[0] / vc.sum()), 4) if len(vc) else None,
               "top5_share": round(float(vc.iloc[:5].sum() / vc.sum()), 4) if len(vc) else None}
        if cold is not None:
            for grp, rows in (("cold", cold), ("warm", ~cold)):
                sg = draws_for(name, rows)
                vg = np.where(np.isnan(sg), fill[:, None], sg).mean(1)
                rec[f"V_{grp}"] = round(float(vg.mean()), 5)
        out["policies"][name] = rec
    out["diffs_vs_base"] = {}
    eligible = []
    for name in preds:
        if name == base:
            continue
        d = V[name] - V[base]                                   # real diff (appeal + herding)
        dn = VN[name] - VN[base]                                # null diff (herding: smaller merged slates only)
        adj = d - dn                                            # appeal beyond the null, paired draws
        da = VA[name] - VA[base]
        old = bool(d.mean() > 2 * d.std() and cov[name].mean() >= 0.5)
        # #112 rule (pre-registered before the labels): appeal beyond the uniform-pick null must clear 2 SE too
        ok = bool(old and adj.mean() > 2 * adj.std())
        z = lambda v: round(float(v.mean() / max(v.std(), 1e-12)), 2)
        out["diffs_vs_base"][name] = {"diff": round(float(d.mean()), 5), "se": round(float(d.std()), 5), "z": z(d),
                                      "null_diff": round(float(dn.mean()), 5), "null_se": round(float(dn.std()), 5),
                                      "adj_diff": round(float(adj.mean()), 5), "adj_se": round(float(adj.std()), 5),
                                      "adj_z": z(adj), "size_adjusted_diff": round(float(da.mean()), 5),
                                      "size_adjusted_z": z(da), "eligible_uncorrected": old, "eligible": ok}
        if ok:
            eligible.append(name)
    out["decision"] = max(eligible, key=lambda n: V[n].mean()) if eligible else base
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_dir")
    ap.add_argument("labels")
    ap.add_argument("preds", nargs="+", help="name=path.csv")
    ap.add_argument("--base", default="k50")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    preds = dict(s.split("=", 1) for s in a.preds)
    out = decide(a.input_dir, a.labels, preds, a.base)
    print(json.dumps(out, indent=2))
    print(f"DECISION: {out['decision']}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
