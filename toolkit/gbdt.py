"""Fast GBDT template: CatBoost, XGBoost or LightGBM, CPU or GPU, binary / multiclass / regression / lambdarank.

Phase 1 recipe (pipeline.py PARAMS, 0.83 AUC lineage): lr 0.03, 127 leaves, min_data_in_leaf 200, feature_fraction 0.7,
bagging 0.8, lambda_l2 10. A bag of small-tree configs (BAG_CFGS) rank-averaged gave the blend gains.

    from toolkit.gbdt import fit, predict_fn, bag
    m = fit(Xtr, ytr, Xva, yva, task="binary", lib="auto", device="gpu")  # early-stops on the validation set
    fn = predict_fn(m)                                           # -> use as an anytime Stage
    models = bag(Xtr, ytr, Xva, yva, n_cfg=2, seeds=(0, 1))      # rank-averaged bag; time each member!

Library choice (`lib=`): "cat" | "xgb" | "lgb" | "auto".
  * "auto" walks AUTO_ORDER: catboost-gpu -> xgboost-gpu -> lightgbm-cpu (the order measured in
    toolkit/gpu_smoke/RESULTS.md), then xgboost-cpu / catboost-cpu; it skips libraries that are not installed and any
    GPU path that fails. With device="cpu" it walks AUTO_ORDER_CPU. An xgboost wheel without CUDA would silently train
    on the CPU when asked for the GPU: that is treated as a GPU failure so the chain moves on.
  * a fixed lib falls back GPU -> CPU on any error.
  * CatBoost parameters are mapped from the LightGBM-style dict (cat_params): depth ~ log2(num_leaves) (symmetric
    trees), l2_leaf_reg = lambda_l2, rsm = feature_fraction (CPU only), Bernoulli subsample = bagging_fraction.
    min_data_in_leaf has no effect on symmetric trees.

Rules of thumb on site:
  * device="gpu" first; on ANY error fall back automatically (fit() does this) and do not debug builds mid-round.
  * Profile predict speed with toolkit.anytime.profile_stages before choosing the shipped size of the bag.
  * Save with save(); the inference script loads with load() and needs only that one GBDT library + numpy.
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
       "multiclass": ("multiclass", "multi_logloss", "multi:softprob", "mlogloss"),
       "regression": ("regression", "l2", "reg:squarederror", "rmse"),
       "rank": ("lambdarank", "ndcg", "rank:ndcg", "ndcg")}
AUTO_ORDER = [("cat", "gpu"), ("xgb", "gpu"), ("lgb", "cpu"), ("xgb", "cpu"), ("cat", "cpu")]
AUTO_ORDER_CPU = [("lgb", "cpu"), ("xgb", "cpu"), ("cat", "cpu")]
_MODULE = {"lgb": "lightgbm", "xgb": "xgboost", "cat": "catboost"}
_EXT = {"lgb": ".txt", "xgb": ".ubj", "cat": ".cbm"}


def _log(*a):
    print("[gbdt]", *a, file=sys.stderr, flush=True)


def _threads():
    return int(os.environ.get("N_THREADS", min(32, os.cpu_count() or 1)))


def available(lib):
    """True if the library imports."""
    try:
        __import__(_MODULE[lib])
        return True
    except Exception:
        return False


def _group_sizes(g):
    """Group ids (rows must be sorted by group) -> sizes, for ranking objectives."""
    g = np.asarray(g)
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    assert len(starts) == len(np.unique(g)), "rank task: rows must be contiguous by group (sort by group first)"
    return np.diff(np.r_[starts, len(g)])


def chain_for(lib="auto", device="gpu", task="binary"):
    """The (lib, device) attempts fit() will make, in order."""
    if lib == "auto":
        chain = [(lb, dv) for lb, dv in (AUTO_ORDER if device != "cpu" else AUTO_ORDER_CPU) if available(lb)]
        if task == "rank":
            chain = [(lb, dv) for lb, dv in chain if lb != "cat"]
        if task == "choice":                 # conditional-logit objective: LightGBM only (custom objective)
            chain = [(lb, dv) for lb, dv in chain if lb == "lgb"] or ([("lgb", "cpu")] if available("lgb") else [])
        return chain
    if task == "choice" and lib != "lgb":
        raise ValueError("task='choice' needs lib='lgb' or 'auto'")
    return [(lib, device), (lib, "cpu")] if device != "cpu" else [(lib, "cpu")]


def fit(Xtr, ytr, Xva=None, yva=None, task="binary", lib="lgb", device="gpu", params=None, rounds=5000,
        early_stop=200, gtr=None, gva=None, seed=0, init_tr=None, init_va=None, cat_cols=None, num_class=None):
    """Train one model. Returns (lib, booster, best_iter) for binary / regression / rank and
    (lib, booster, best_iter, num_class) for multiclass (labels 0..num_class-1). See the module docstring for `lib`."""
    params = {**PARAMS, **(params or {})}
    if task == "multiclass" and num_class is None:
        num_class = int(np.max(ytr)) + 1
    chain = chain_for(lib, device, task)
    if not chain:
        raise RuntimeError("no GBDT library available (lightgbm / xgboost / catboost)")
    for k, (lb, dev) in enumerate(chain):
        t = time.monotonic()
        try:
            if lb == "lgb":
                m = _fit_lgb(Xtr, ytr, Xva, yva, task, dev, params, rounds, early_stop, gtr, gva, seed, init_tr, init_va,
                             cat_cols, num_class)
            elif lb == "xgb":
                m = _fit_xgb(Xtr, ytr, Xva, yva, task, dev, params, rounds, early_stop, gtr, gva, seed, init_tr, init_va,
                             num_class)
            elif lb == "cat":
                m = _fit_cat(Xtr, ytr, Xva, yva, task, dev, params, rounds, early_stop, seed, init_tr, init_va, num_class)
            else:
                raise ValueError(f"unknown lib {lb!r}")
            _log(f"{lb} on {dev}: best_iter {m[2]} in {time.monotonic() - t:.0f}s")
            return m + ((num_class,) if task == "multiclass" else ())
        except Exception as e:
            if k == len(chain) - 1:
                raise
            _log(f"{lb} {dev} failed ({type(e).__name__}: {str(e)[:120]}); trying {chain[k + 1]}")


def _group_softmax(z, sizes):
    """Softmax of z within contiguous groups of the given sizes."""
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    gid = np.repeat(np.arange(len(sizes)), sizes)
    zmax = np.maximum.reduceat(z, starts)
    e = np.exp(z - zmax[gid])
    return e / np.add.reduceat(e, starts)[gid]


def choice_objective(sizes):
    """Conditional-logit (multinomial choice within a group) objective for LightGBM: each group is one displayed slate
    with exactly one chosen row (label 1); loss = -log softmax(z)[chosen]. Gradient p - y, Hessian p (1 - p)."""
    sizes = np.asarray(sizes, np.int64)

    def fobj(preds, data):
        y = data.get_label()
        pr = _group_softmax(np.asarray(preds, float), sizes)
        return pr - y, np.maximum(pr * (1.0 - pr), 1e-6)
    return fobj


def choice_feval(sizes):
    """Mean -log P(chosen row | its group) under the group softmax (lower is better)."""
    sizes = np.asarray(sizes, np.int64)

    def feval(preds, data):
        y = data.get_label()
        pr = _group_softmax(np.asarray(preds, float), sizes)
        return "choice_nll", float(-np.log(np.maximum(pr[y > 0], 1e-12)).sum() / len(sizes)), False
    return feval


def _fit_lgb_choice(Xtr, ytr, Xva, yva, dev, p, rounds, es, gtr, gva, seed):
    """task='choice': LightGBM with the conditional-logit objective; gtr / gva are group ids (contiguous)."""
    import lightgbm as lgb
    st, sv = _group_sizes(gtr), (_group_sizes(gva) if Xva is not None else None)
    prm = dict({k: v for k, v in p.items() if k not in ("n", "depth")}, objective=choice_objective(st), metric="None",
               seed=seed, num_threads=_threads())
    if dev != "cpu":
        prm["device_type"] = "cuda" if dev in ("gpu", "cuda") else dev
    dtr = lgb.Dataset(Xtr, ytr, params={"feature_pre_filter": False})
    vs, cb, fe = [], [lgb.log_evaluation(200)], None
    if Xva is not None:
        vs = [lgb.Dataset(Xva, yva, reference=dtr)]
        cb.append(lgb.early_stopping(es, verbose=False))
        fe = choice_feval(sv)
    b = lgb.train(prm, dtr, rounds if vs else p.get("n", 1500), valid_sets=vs, feval=fe, callbacks=cb)
    return ("lgb", b, b.best_iteration or b.current_iteration())


def _fit_lgb(Xtr, ytr, Xva, yva, task, dev, p, rounds, es, gtr, gva, seed, itr, iva, cat_cols, num_class=None):
    import lightgbm as lgb
    if task == "choice":
        return _fit_lgb_choice(Xtr, ytr, Xva, yva, dev, p, rounds, es, gtr, gva, seed)
    obj, met, _, _ = OBJ[task]
    prm = dict({k: v for k, v in p.items() if k not in ("n", "depth")}, objective=obj, metric=met, seed=seed,
               num_threads=_threads())
    if task == "multiclass":
        prm["num_class"] = num_class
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


def _fit_xgb(Xtr, ytr, Xva, yva, task, dev, p, rounds, es, gtr, gva, seed, itr, iva, num_class=None):
    import xgboost as xgb
    if dev != "cpu" and not xgb.build_info().get("USE_CUDA", False):
        raise RuntimeError("this xgboost build has no CUDA (it would silently train on the CPU)")
    _, _, obj, met = OBJ[task]
    prm = dict(objective=obj, eval_metric=met, eta=p["learning_rate"], max_leaves=p["num_leaves"], grow_policy="lossguide",
               max_depth=0, min_child_weight=p["min_data_in_leaf"] / 20, colsample_bytree=p["feature_fraction"],
               subsample=p["bagging_fraction"], reg_lambda=p["lambda_l2"], tree_method="hist", seed=seed,
               nthread=_threads(), device="cuda" if dev != "cpu" else "cpu", max_bin=255)
    if task == "multiclass":
        prm["num_class"] = num_class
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


def cat_params(p, task, dev, seed):
    """Map the LightGBM-style parameter dict to CatBoost parameters."""
    depth = int(p.get("depth", min(10, max(4, round(float(np.log2(max(p["num_leaves"], 2))))))))
    loss = {"binary": "Logloss", "multiclass": "MultiClass", "regression": "RMSE"}[task]
    # same early-stopping metric on CPU and GPU (CatBoost's AUC metric is CPU-only), so the shipped size does not
    # depend on which device trained it
    metric = {"binary": "Logloss", "multiclass": "MultiClass", "regression": "RMSE"}[task]
    prm = dict(loss_function=loss, eval_metric=metric, learning_rate=p["learning_rate"], depth=depth,
               l2_leaf_reg=p.get("lambda_l2", 3.0), random_seed=seed, thread_count=_threads(),
               task_type="GPU" if dev != "cpu" else "CPU", allow_writing_files=False, verbose=False)
    if dev == "cpu" and p.get("feature_fraction", 1.0) < 1.0:
        prm["rsm"] = p["feature_fraction"]                 # GPU rsm is pairwise-only in CatBoost
    if p.get("bagging_fraction", 1.0) < 1.0:
        prm.update(bootstrap_type="Bernoulli", subsample=p["bagging_fraction"])
    return prm


def _fit_cat(Xtr, ytr, Xva, yva, task, dev, p, rounds, es, seed, itr, iva, num_class=None):
    import catboost as cb
    if task == "rank":
        raise ValueError("rank task: use lib='lgb' or 'xgb'")
    prm = cat_params(p, task, dev, seed)
    if task == "multiclass":
        prm["classes_count"] = num_class
    dtr = cb.Pool(Xtr, ytr, baseline=itr)
    dva = cb.Pool(Xva, yva, baseline=iva) if Xva is not None else None
    b = cb.CatBoost(dict(prm, iterations=rounds if dva is not None else p.get("n", 1500)))
    b.fit(dtr, eval_set=dva, early_stopping_rounds=es if dva is not None else None, use_best_model=False)
    best = b.get_best_iteration() if dva is not None else None
    return ("cat", b, (best + 1) if best is not None else b.tree_count_)


def predict(m, X, raw=True, init=None):
    """Raw margin by default (rank-averaging / blending in logit space). init = backbone margin added back.
    Multiclass models return (n, num_class): raw margins, or softmax probabilities with raw=False."""
    lib, b, it = m[:3]
    multi = len(m) > 3
    if lib == "lgb":
        p = b.predict(X, num_iteration=it, raw_score=raw or multi)
    elif lib == "cat":
        p = b.predict(X, prediction_type="RawFormulaVal", ntree_end=it, thread_count=_threads())
        if not raw and not multi and b.get_params().get("loss_function") == "Logloss":
            p = 1.0 / (1.0 + np.exp(-np.asarray(p, float)))
    else:
        import xgboost as xgb
        p = b.predict(xgb.DMatrix(X, base_margin=init, nthread=_threads()), iteration_range=(0, it),
                      output_margin=raw or multi)
        init = None                                        # xgboost adds base_margin itself
    p = np.asarray(p, float)
    if multi:
        p = p.reshape(len(X), m[3])
        if init is not None:
            p = p + init
        if raw:
            return p
        e = np.exp(p - p.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)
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
    lib, b, it = m[:3]
    b.save_model(path + _EXT[lib])
    with open(path + ".meta", "w") as f:
        f.write(f"{lib} {it}" + (f" {m[3]}" if len(m) > 3 else "") + "\n")


def load(path):
    lib, it, *nc = open(path + ".meta").read().split()
    tail = (int(nc[0]),) if nc else ()
    if lib == "lgb":
        import lightgbm as lgb
        return ("lgb", lgb.Booster(model_file=path + ".txt"), int(it)) + tail
    if lib == "cat":
        import catboost as cb
        b = cb.CatBoost()
        b.load_model(path + ".cbm")
        return ("cat", b, int(it)) + tail
    import xgboost as xgb
    b = xgb.Booster()
    b.load_model(path + ".ubj")
    return ("xgb", b, int(it)) + tail


def importance(m, names=None, top=25):
    lib, b = m[0], m[1]
    if lib == "lgb":
        g = b.feature_importance("gain")
        names = names or b.feature_name()
    elif lib == "cat":
        g = np.asarray(b.get_feature_importance())
        names = names or [f"f{i}" for i in range(len(g))]
    else:
        d = b.get_score(importance_type="total_gain")
        names = names or list(d)
        g = np.array([d.get(n, 0.0) for n in names])
    o = np.argsort(-g)[:top]
    return [(names[i], float(g[i])) for i in o]
