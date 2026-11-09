"""Fast GBDT template: LightGBM (default) or XGBoost, CPU or GPU, binary / regression / lambdarank.

Phase 1 recipe (pipeline.py PARAMS, 0.83 AUC lineage): lr 0.03, 127 leaves, min_data_in_leaf 200, feature_fraction 0.7,
bagging 0.8, lambda_l2 10. A bag of small-tree configs (BAG_CFGS) rank-averaged gave the blend gains.

    from toolkit.gbdt import fit, predict_fn, bag
    m = fit(Xtr, ytr, Xva, yva, task="binary", device="gpu")      # early-stops on the validation set
    fn = predict_fn(m)                                           # -> use as an anytime Stage
    models = bag(Xtr, ytr, Xva, yva, n_cfg=2, seeds=(0, 1))      # rank-averaged bag; time each member!

Rules of thumb on site:
  * device="gpu" first; on ANY error fall back to CPU automatically (fit() does this) and do not debug builds mid-round.
  * Profile predict speed with toolkit.anytime.profile_stages before choosing the shipped size of the bag.
  * Save with save(); the inference script loads with load() and needs only lightgbm / xgboost + numpy.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

PARAMS = dict(learning_rate=0.03, num_leaves=127, min_data_in_leaf=200, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1)
BAG_CFGS = [dict(num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03),
            dict(num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, learning_rate=0.02),
            dict(num_leaves=15, min_data_in_leaf=3000, feature_fraction=0.5, learning_rate=0.02),
            dict(num_leaves=31, min_data_in_leaf=2000, feature_fraction=0.35, learning_rate=0.02, lambda_l2=30)]
OBJ = {"binary": ("binary", "auc", "binary:logistic", "auc"),
       "regression": ("regression", "l2", "reg:squarederror", "rmse"),
       "rank": ("lambdarank", "ndcg", "rank:ndcg", "ndcg")}


def _log(*a):
    print("[gbdt]", *a, file=sys.stderr, flush=True)


def _threads():
    return int(os.environ.get("N_THREADS", min(32, os.cpu_count() or 1)))


def _group_sizes(g):
    """Group ids (rows must be sorted by group) -> sizes, for ranking objectives."""
    g = np.asarray(g)
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    assert len(starts) == len(np.unique(g)), "rank task: rows must be contiguous by group (sort by group first)"
    return np.diff(np.r_[starts, len(g)])


def fit(Xtr, ytr, Xva=None, yva=None, task="binary", lib="lgb", device="gpu", params=None, rounds=5000,
        early_stop=200, gtr=None, gva=None, seed=0, init_tr=None, init_va=None, cat_cols=None):
    """Train one model. Falls back GPU -> CPU on any error. Returns (lib, booster, best_iter)."""
    params = {**PARAMS, **(params or {})}
    for dev in ([device, "cpu"] if device != "cpu" else ["cpu"]):
        t = time.monotonic()
        try:
            if lib == "lgb":
                m = _fit_lgb(Xtr, ytr, Xva, yva, task, dev, params, rounds, early_stop, gtr, gva, seed, init_tr, init_va, cat_cols)
            else:
                m = _fit_xgb(Xtr, ytr, Xva, yva, task, dev, params, rounds, early_stop, gtr, gva, seed, init_tr, init_va)
            _log(f"{lib} on {dev}: best_iter {m[2]} in {time.monotonic() - t:.0f}s")
            return m
        except Exception as e:
            if dev == "cpu":
                raise
            _log(f"{lib} {dev} failed ({type(e).__name__}: {str(e)[:120]}); falling back to CPU")


def _fit_lgb(Xtr, ytr, Xva, yva, task, dev, p, rounds, es, gtr, gva, seed, itr, iva, cat_cols):
    import lightgbm as lgb
    obj, met, _, _ = OBJ[task]
    prm = dict(p, objective=obj, metric=met, seed=seed, num_threads=_threads())
    if dev != "cpu":
        prm["device_type"] = "cuda" if dev in ("gpu", "cuda") else dev
    kw = dict(categorical_feature=cat_cols or "auto", params={"feature_pre_filter": False})
    dtr = lgb.Dataset(Xtr, ytr, group=_group_sizes(gtr) if task == "rank" else None, init_score=itr, **kw)
    vs, cb = [], [lgb.log_evaluation(200)]
    if Xva is not None:
        vs = [lgb.Dataset(Xva, yva, group=_group_sizes(gva) if task == "rank" else None, init_score=iva, reference=dtr)]
        cb.append(lgb.early_stopping(es, verbose=False))
    b = lgb.train(prm, dtr, rounds if vs else p.get("n", 1500), valid_sets=vs, callbacks=cb)
    return ("lgb", b, b.best_iteration or b.current_iteration())


def _fit_xgb(Xtr, ytr, Xva, yva, task, dev, p, rounds, es, gtr, gva, seed, itr, iva):
    import xgboost as xgb
    _, _, obj, met = OBJ[task]
    prm = dict(objective=obj, eval_metric=met, eta=p["learning_rate"], max_leaves=p["num_leaves"], grow_policy="lossguide",
               max_depth=0, min_child_weight=p["min_data_in_leaf"] / 20, colsample_bytree=p["feature_fraction"],
               subsample=p["bagging_fraction"], reg_lambda=p["lambda_l2"], tree_method="hist", seed=seed,
               nthread=_threads(), device="cuda" if dev != "cpu" else "cpu", max_bin=255)
    dtr = xgb.DMatrix(Xtr, ytr, base_margin=itr)
    if task == "rank":
        dtr.set_group(_group_sizes(gtr))
    ev = []
    if Xva is not None:
        dva = xgb.DMatrix(Xva, yva, base_margin=iva)
        if task == "rank":
            dva.set_group(_group_sizes(gva))
        ev = [(dva, "va")]
    b = xgb.train(prm, dtr, rounds if ev else p.get("n", 1500), evals=ev, early_stopping_rounds=es if ev else None,
                  verbose_eval=200)
    return ("xgb", b, (b.best_iteration + 1) if ev else b.num_boosted_rounds())


def predict(m, X, raw=True, init=None):
    """Raw margin by default (rank-averaging / blending in logit space). init = backbone margin added back."""
    lib, b, it = m
    if lib == "lgb":
        p = b.predict(X, num_iteration=it, raw_score=raw)
    else:
        import xgboost as xgb
        p = b.predict(xgb.DMatrix(X, base_margin=init), iteration_range=(0, it), output_margin=raw)
        return p
    return p if init is None else p + init


def predict_fn(m):
    return lambda X: predict(m, X)


def bag(Xtr, ytr, Xva, yva, n_cfg=4, seeds=(0,), **kw):
    """Train BAG_CFGS[:n_cfg] x seeds. Return list of models; combine with rank_avg(preds)."""
    out = []
    for cfg in BAG_CFGS[:n_cfg]:
        for s in seeds:
            out.append(fit(Xtr, ytr, Xva, yva, params=cfg, seed=s, **kw))
    return out


def rank_avg(preds):
    """Rank-average a list of prediction arrays to [0, 1] (monotone-invariant; what Phase 1 blends used)."""
    r = np.zeros(len(preds[0]))
    for p in preds:
        r += np.argsort(np.argsort(p, kind="stable"), kind="stable")
    return r / (len(preds) * max(len(r) - 1, 1))


def save(m, path):
    lib, b, it = m
    b.save_model(path + (".txt" if lib == "lgb" else ".ubj"))
    with open(path + ".meta", "w") as f:
        f.write(f"{lib} {it}\n")


def load(path):
    lib, it = open(path + ".meta").read().split()
    if lib == "lgb":
        import lightgbm as lgb
        return ("lgb", lgb.Booster(model_file=path + ".txt"), int(it))
    import xgboost as xgb
    b = xgb.Booster()
    b.load_model(path + ".ubj")
    return ("xgb", b, int(it))


def importance(m, names=None, top=25):
    lib, b, _ = m
    if lib == "lgb":
        g = b.feature_importance("gain")
        names = names or b.feature_name()
    else:
        d = b.get_score(importance_type="total_gain")
        names = names or list(d)
        g = np.array([d.get(n, 0.0) for n in names])
    o = np.argsort(-g)[:top]
    return [(names[i], float(g[i])) for i in o]
