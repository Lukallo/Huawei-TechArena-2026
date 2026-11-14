"""Distilled fast stage 0 (zero's candidate, 2026-11-08): a small model trained to mimic the full model / blend,
so the anytime wrapper's cheapest stage already scores close to the best one.

    from toolkit.distill import distill, report
    student = distill(Xtr, teacher_margin_tr, top_k=30, num_leaves=15, rounds=300)   # regress on teacher LOGITS
    print(report(student, Xva, yva, teacher_margin_va))   # AUC student vs teacher, rows/s, agreement

Train the student on the teacher's raw margins (logit space) of data the teacher did NOT train on (out-of-fold
predictions, or a held-out slice), otherwise it learns the teacher's overfit.
ONNX export is not included: onnxmltools isn't on our package list, and a 15-leaf × 300-tree LightGBM model
already predicts millions of rows per second per core. Measure before adding a dependency.

**Pre-registered kill test (rehearsal, Phase 1 data):** a student with top-30 features, 15 leaves and 300 rounds vs the full
blend on the same validation cut. KEEP if the AUC gap is ≤ 0.002 AND the student predicts ≥ 10× faster than the
full pipeline. Otherwise stage 0 stays a popularity / prior model.
"""
from __future__ import annotations

import time

import numpy as np


def distill(X, teacher_margin, top_k: int | None = 30, num_leaves: int = 15, rounds: int = 300, lr: float = 0.1,
            seed: int = 0, n_threads: int | None = None, feature_names=None):
    import lightgbm as lgb
    X = np.asarray(X)
    cols = np.arange(X.shape[1])
    prm = dict(objective="regression", learning_rate=lr, num_leaves=num_leaves, min_data_in_leaf=200,
               feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=seed)
    if n_threads:
        prm["num_threads"] = n_threads
    if top_k is not None and top_k < X.shape[1]:
        # pick features by gain of a quick probe model on the teacher target
        probe = lgb.train(prm, lgb.Dataset(X, teacher_margin), 60)
        cols = np.sort(np.argsort(-probe.feature_importance("gain"))[:top_k])
    b = lgb.train(prm, lgb.Dataset(X[:, cols], teacher_margin), rounds)
    names = [feature_names[i] for i in cols] if feature_names is not None else None
    return {"booster": b, "cols": cols, "names": names}


def predict(student, X):
    return student["booster"].predict(np.asarray(X)[:, student["cols"]])


def stage_fn(student):
    """For toolkit.anytime.Stage(...): fn(X_chunk) -> margins."""
    return lambda X: predict(student, X)


def report(student, Xva, yva, teacher_va, teacher_rows_per_s: float | None = None) -> dict:
    from toolkit.valid import AUC
    t = time.monotonic()
    p = predict(student, Xva)
    dt = max(time.monotonic() - t, 1e-9)
    out = {"auc_student": AUC(yva, p)(), "auc_teacher": AUC(yva, teacher_va)(),
           "corr_with_teacher": float(np.corrcoef(p, teacher_va)[0, 1]),
           "student_rows_per_s": len(p) / dt, "n_features": int(len(student["cols"]))}
    out["auc_gap"] = out["auc_teacher"] - out["auc_student"]
    if teacher_rows_per_s:
        out["speedup"] = out["student_rows_per_s"] / teacher_rows_per_s
    out["keep"] = bool(out["auc_gap"] <= 0.002 and out.get("speedup", np.inf) >= 10)
    return out
