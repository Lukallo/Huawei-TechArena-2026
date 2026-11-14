"""Round-2 settings from round-1 labels. See DECIDE_R2.md (rules) and COLD_R2.md.

usage: decide_r2.py ROUND1_INPUT LABELS.csv A=predsA B=predsB [C=... ...] [--null]
  preds: rowid,itemID CSV (nihal/dump_preds.py, run_k.py) or JSON ([[rowid, item], ...] or {rowid: item}).
  A = what we submitted (alpha 0), B = alpha 1 from the SAME round-1 model (main's solution.py + item_ctr.json in the
  unzipped round-1 folder: see DECIDE_R2.md "How to run").
  --null: also run every comparison on NULL labels (same slates, the click moved to a uniformly random item of each
  clicked slate). The adjusted share must show no gain there (#112).

Two shares per item, on clicked label events (pooled slates, duplicates merged):
  raw  s(i)  = clicks(i) / #clicked slates holding i              (what the official score sees, includes herding)
  adj  s*(i) = clicks(i) / sum over those slates of 1/|slate|      (appeal only: 1.0 = random pick; #112)
"""
import sys, json, numpy as np, pandas as pd

args = [a for a in sys.argv[1:] if not a.startswith("--")]
NULL = "--null" in sys.argv
inp, labp = args[0].rstrip("/"), args[1]
preds = dict(a.split("=", 1) for a in args[2:])


def load_preds(f):
    if f.endswith(".csv"):
        d = pd.read_csv(f, dtype=str)
        return dict(zip(d.iloc[:, 0], d.iloc[:, 1]))
    o = json.load(open(f))
    return dict(o) if isinstance(o, list) else o


lab = pd.read_csv(labp, dtype={"event_id": str, "user_id": str, "itemID": str})
x = pd.read_csv(inp + "/x_pred.csv", dtype=str)
fb = pd.read_json(inp + "/feedback.jsonl", lines=True, convert_dates=False)
cat = pd.read_csv(inp + "/catalog.csv", dtype={"itemID": str})
lab = lab.drop_duplicates(["event_id", "itemID"])                     # pooled slate: an item counts once
ev = lab.groupby("event_id").clicked.max()
L = lab[lab.event_id.isin(ev.index[ev == 1])].copy()
eids = pd.Index(sorted(L.event_id.unique())); L["e"] = eids.get_indexer(L.event_id); nE = len(eids)
L = L.sort_values(["e", "itemID"], kind="stable").reset_index(drop=True)   # each slate contiguous (nullify relies on it)
L["n"] = L.groupby("e").itemID.transform("size")
rng = np.random.default_rng(0)
W = rng.multinomial(nE, np.ones(nE) / nE, size=1000).astype(float)
seenU = set(fb.user_id)
P = {k: x.rowid.map(load_preds(f)) for k, f in preds.items()}
print(f"label events {len(ev)}, clicked {nE}, click rate {ev.mean():.3f}, distinct items/slate median "
      f"{L.groupby('e').size().median():.0f}, rows matched in preds: " +
      ", ".join(f"{k} {v.notna().mean():.3f}" for k, v in P.items()))


def nullify(L):
    """Move each clicked slate's click to a uniformly random item of that slate."""
    L = L.copy()
    sz = L.groupby("e", sort=True).size().values                     # L is sorted by e: groups are contiguous
    r = rng.integers(0, sz)
    L["clicked"] = (L.groupby("e").cumcount().values == np.repeat(r, sz)).astype(int)
    return L


def item_tables(L):
    """per item: (raw bootstrap shares (B, nI), adj bootstrap shares, point raw, point adj, item index)."""
    items = pd.Index(sorted(L.itemID.unique())); i = items.get_indexer(L.itemID)
    import scipy.sparse as sp
    on = sp.csr_matrix((np.ones(len(L)), (L.e, i)), shape=(nE, len(items)))
    inv = sp.csr_matrix((1.0 / L.n.values, (L.e, i)), shape=(nE, len(items)))
    ck = sp.csr_matrix((L.clicked.values.astype(float), (L.e, i)), shape=(nE, len(items)))
    Wm = sp.csr_matrix(np.vstack([np.ones((1, nE)), W]))
    a, iv, c = (np.asarray((Wm @ M).todense()) for M in (on, inv, ck))
    with np.errstate(invalid="ignore", divide="ignore"):
        raw, adj = np.where(a > 0, c / a, np.nan), np.where(iv > 0, c / iv, np.nan)
    return items, raw, adj


def values(items, S, rowmask=None):
    """V per bootstrap draw (row 0 = point) for every policy; rows whose item never sat on a clicked slate get the
    mean over A's covered rows (neutral fill)."""
    out, cov = {}, {}
    fill = None
    for k in ["A"] + [k for k in P if k != "A"]:
        o = P[k] if rowmask is None else P[k][rowmask]
        idx = items.get_indexer(o.fillna(""))
        v = np.where(idx[None, :] >= 0, S[:, np.maximum(idx, 0)], np.nan)
        cov[k] = float(np.mean(~np.isnan(v[0])))
        if fill is None:
            fill = np.nanmean(v, 1)
        out[k] = np.where(np.isnan(v), fill[:, None], v).mean(1)
    return out, cov


def report(tag, L_):
    items, raw, adj = item_tables(L_)
    print(f"== {tag}")
    for nm, S in (("raw", raw), ("adj", adj)):
        V, cov = values(items, S)
        print(f"  [{nm}] " + "  ".join(f"V({k}) {V[k][0]:.4f} (cov {cov[k]:.2f})" for k in V))
        for k in V:
            if k == "A":
                continue
            d = V[k][1:] - V["A"][1:]
            print(f"  [{nm}] V({k})-V(A) {np.mean(d):+.4f} +- {np.std(d):.4f} (z {np.mean(d) / max(np.std(d), 1e-12):.1f})")
    return items, raw, adj


items, raw, adj = report("REAL labels", L)
if NULL:
    report("NULL labels (random pick within each clicked slate): adj must show no gain", nullify(L))

# ---- past clicks (for #90), never-seen users (cold_k), late items: adj and raw shares on clicked slates ----
past = fb[fb.clicked_item.notna()].groupby("user_id").clicked_item.apply(set).to_dict()


def group_share(mask, tag):
    m = mask
    a = np.bincount(L.e[m], minlength=nE).astype(float); iv = np.bincount(L.e[m], 1.0 / L.n[m], minlength=nE)
    c = np.bincount(L.e[m], L.clicked[m], minlength=nE)
    with np.errstate(invalid="ignore", divide="ignore"):
        r, s = (W @ c) / (W @ a), (W @ c) / (W @ iv)
    print(f"  {tag:34s} raw {c.sum() / max(a.sum(), 1):.4f}  adj {c.sum() / max(iv.sum(), 1e-9):.3f}  n {int(a.sum())}")
    return r, s


print("== groups (adj 1.0 = what a random pick would give)")
pc = np.array([i in past.get(u, ()) for u, i in zip(L.user_id, L.itemID)])
r1, s1 = group_share(pc, "user's own past clicks")
r0, s0 = group_share(~pc, "other items")
print(f"  past - other: raw {np.nanmean(r1 - r0):+.4f} +- {np.nanstd(r1 - r0):.4f} | adj {np.nanmean(s1 - s0):+.3f} +- {np.nanstd(s1 - s0):.3f}")
fl = fb.explode("displayed_items")
it = fl.groupby("displayed_items").size().rename("imp").to_frame().join(
    fb[fb.clicked_item.notna()].groupby("clicked_item").size().rename("clk")).fillna(0)
mm = it.clk.sum() / it.imp.sum(); it["s300"] = (it.clk + 300 * mm) / (it.imp + 300)
top20 = set(it.s300.sort_values(ascending=False).index[:20])
newu = ~L.user_id.isin(seenU).values
gave = P["A"][~x.user_id.isin(seenU)].value_counts().index[0]
ra, sa = group_share(newu & L.itemID.isin(top20).values, "new users: top-20 a300 set")
rb, sb = group_share(newu & (L.itemID.values == gave), f"new users: our item {gave[-6:]}")
print(f"  top20 - ours (new users): raw {np.nanmean(ra - rb):+.4f} +- {np.nanstd(ra - rb):.4f} | adj {np.nanmean(sa - sb):+.3f} +- {np.nanstd(sa - sb):.3f}")
late = set(cat.itemID[cat.valid_from > cat.valid_from.min()])
rl, sl = group_share(L.itemID.isin(late).values, "late-arrival items")
ro, so = group_share(~L.itemID.isin(late).values, "other items")
print(f"  late - other: raw {np.nanmean(rl - ro):+.4f} +- {np.nanstd(rl - ro):.4f} | adj {np.nanmean(sl - so):+.3f} +- {np.nanstd(sl - so):.3f}")
print("== our most-offered round-1 items (A)")
pa = P["A"].value_counts()
for k, v in pa.head(8).items():
    m_ = L.itemID.values == k
    print(f"  {k[-6:]} rows {v:6d}  raw {L.clicked[m_].mean() if m_.any() else float('nan'):.4f}  "
          f"adj {L.clicked[m_].sum() / max((1 / L.n[m_]).sum(), 1e-9):.3f}  n {int(m_.sum())}")
