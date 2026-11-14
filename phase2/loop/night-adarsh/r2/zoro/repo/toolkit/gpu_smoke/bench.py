"""GPU smoke benchmarks for the venue H100 (and a CPU dry run). One subcommand per step; each prints exactly one
line `RESULT {json}` at the end (run_all.sh collects it). Synthetic data only; no competition data.

    python toolkit/gpu_smoke/bench.py env
    python toolkit/gpu_smoke/bench.py faiss [--n 1000000 --d 64]
    python toolkit/gpu_smoke/bench.py gbdt  [--rows 2000000 --feats 120 --rounds 500]
    python toolkit/gpu_smoke/bench.py infer [--users 100000]

GPU paths are called WITHOUT the toolkit's silent CPU fallback, so a GPU failure shows up as a failure here.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
import traceback

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)


def result(**kw):
    if os.environ.get("EXPECT_GPU") == "1" and not has_cuda():
        kw["ok"] = False
        kw["error"] = (kw.get("error") or "") + " | EXPECT_GPU=1 but torch sees no CUDA: GPU numbers are invalid"
    print("RESULT " + json.dumps(kw, default=str), flush=True)


def has_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


def try_(fn, *a, **kw):
    """Run fn; return (value, seconds, error string or None)."""
    t = time.monotonic()
    try:
        return fn(*a, **kw), time.monotonic() - t, None
    except Exception as e:  # noqa: BLE001
        return None, time.monotonic() - t, f"{type(e).__name__}: {str(e)[:300]}"


def auc(y, p):
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool); r = rankdata(p)
    npos, nneg = y.sum(), (~y).sum()
    return float((r[y].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1))


# ------------------------------------------------------------------------------------------------------------ env
def cmd_env(a):
    out = dict(python=sys.version.split()[0], platform=platform.platform(), cpus=os.cpu_count())
    try:
        out["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError):
        pass
    for mod in ["numpy", "scipy", "sklearn", "pandas", "polars", "pyarrow", "lightgbm", "xgboost", "catboost",
                "faiss", "torch"]:
        try:
            out[mod] = __import__(mod).__version__
        except Exception as e:  # noqa: BLE001
            out[mod] = f"MISSING ({type(e).__name__})"
    try:
        import torch
        out.update(torch_cuda=torch.version.cuda, cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            out.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 1), bf16=torch.cuda.is_bf16_supported())
            x = torch.randn(4096, 4096, device="cuda"); torch.cuda.synchronize(); t = time.monotonic()
            for _ in range(20):
                x @ x
            torch.cuda.synchronize(); out["matmul_tflops_fp32"] = round(20 * 2 * 4096**3 / (time.monotonic() - t) / 1e12, 1)
    except Exception as e:  # noqa: BLE001
        out["torch_error"] = str(e)[:200]
    result(step="env", ok=True, **out)


# ---------------------------------------------------------------------------------------------------------- faiss
def cmd_faiss(a):
    import faiss
    rng = np.random.default_rng(0)
    xb = rng.standard_normal((a.n, a.d), dtype=np.float32); xq = xb[:10000] + 0.01
    out = dict(step="faiss", n=a.n, d=a.d, faiss=faiss.__version__, gpus=getattr(faiss, "get_num_gpus", lambda: 0)())
    cpu = faiss.IndexFlatIP(a.d); cpu.add(xb)
    _, out["cpu_search_10k_s"], _ = try_(cpu.search, xq, 50)
    ok_gpu = False
    if out["gpus"] > 0:
        def gpu_run():
            res = faiss.StandardGpuResources()
            g = faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatIP(a.d)); g.add(xb)
            g.search(xq[:100], 50)                       # warm-up
            t = time.monotonic(); D, I = g.search(xq, 50); s = time.monotonic() - t
            _, Ic = cpu.search(xq[:1000], 50)
            return s, float((I[:1000, 0] == Ic[:, 0]).mean())
        v, _, err = try_(gpu_run)
        if v:
            out["gpu_search_10k_s"], out["gpu_top1_agrees_cpu"] = v
            ok_gpu = v[1] > 0.99
        out["gpu_error"] = err
    result(ok=ok_gpu or not has_cuda(), gpu_ok=ok_gpu, **out)


# ----------------------------------------------------------------------------------------------------------- gbdt
def synth_tab(rows, feats, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((rows, feats), dtype=np.float32)
    w = rng.standard_normal(feats).astype(np.float32) * (rng.random(feats) < 0.3)
    z = X @ w * 0.3 + 0.5 * np.sin(X[:, 0] * X[:, 1]) + 0.4 * (X[:, 2] > 1) - 2.5
    y = (rng.random(rows) < 1 / (1 + np.exp(-z))).astype(np.float32)
    return X, y


def cmd_gbdt(a):
    from toolkit import gbdt
    X, y = synth_tab(a.rows, a.feats)
    n = int(len(y) * 0.8); Xtr, ytr, Xva, yva = X[:n], y[:n], X[n:], y[n:]
    devs = ["cuda", "cpu"] if has_cuda() else ["cpu"]
    if a.devices:
        devs = [d for d in a.devices.split(",") if d == "cpu" or has_cuda()] or ["cpu"]
    runs = []
    for lib in a.libs.split(","):
        for dev in devs:
            def fit_one():
                if lib == "lgb":
                    return gbdt._fit_lgb(Xtr, ytr, Xva, yva, "binary", dev, dict(gbdt.PARAMS), a.rounds, a.rounds + 1,
                                         None, None, 0, None, None, None)
                if lib == "xgb":
                    return gbdt._fit_xgb(Xtr, ytr, Xva, yva, "binary", dev, dict(gbdt.PARAMS), a.rounds, a.rounds + 1,
                                         None, None, 0, None, None)
                from catboost import CatBoostClassifier
                m = CatBoostClassifier(iterations=a.rounds, depth=8, learning_rate=0.05, verbose=0, allow_writing_files=False,
                                       task_type="GPU" if dev == "cuda" else "CPU",
                                       thread_count=int(os.environ.get("N_THREADS", os.cpu_count() or 1)))
                m.fit(Xtr, ytr)
                return ("cat", m, a.rounds)
            m, t_fit, err = try_(fit_one)
            r = dict(lib=lib, dev=dev, fit_s=round(t_fit, 1), error=err)
            if m is not None and lib == "xgb":
                try:   # the device xgboost actually used (it can warn and fall back to CPU)
                    r["xgb_device_used"] = json.loads(m[1].save_config())["learner"]["generic_param"]["device"]
                except Exception as e:  # noqa: BLE001
                    r["xgb_device_used"] = f"unknown ({type(e).__name__})"
                if dev == "cuda" and not str(r["xgb_device_used"]).startswith("cuda"):
                    r["error"] = f"xgboost ran on {r['xgb_device_used']}, not cuda"
            if m is not None:
                pred = (lambda X_: m[1].predict_proba(X_)[:, 1]) if lib == "cat" else (lambda X_: gbdt.predict(m, X_))
                p, t_pred, perr = try_(pred, Xva)
                r.update(predict_s=round(t_pred, 2), auc=round(auc(yva, p), 5) if p is not None else None,
                         predict_error=perr)
            print(json.dumps(r), flush=True)
            runs.append(r)
    gpu = [r for r in runs if r["dev"] == "cuda"]
    result(step="gbdt", ok=all(r["error"] is None for r in runs if r["dev"] == "cpu"),
           gpu_ok={r["lib"]: r["error"] is None for r in gpu}, rows=a.rows, feats=a.feats, rounds=a.rounds, runs=runs)


# ---------------------------------------------------------------------------------------------------------- infer
def cmd_infer(a):
    """Load + predict timings for saved models, GPU and CPU (the inference VM may have no GPU)."""
    from toolkit import gbdt
    out = dict(step="infer", users=a.users, runs=[])
    X, y = synth_tab(200_000, a.feats, seed=1)
    Xq, _ = synth_tab(a.users * a.cands, a.feats, seed=2)
    with tempfile.TemporaryDirectory() as d:
        for lib in ["lgb", "xgb"]:
            m = gbdt.fit(X[:150_000], y[:150_000], X[150_000:], y[150_000:], lib=lib, device="cpu", rounds=a.rounds,
                         early_stop=a.rounds + 1)
            path = os.path.join(d, f"m_{lib}")
            gbdt.save(m, path)
            m2, t_load, err = try_(gbdt.load, path)
            _, t_pred, perr = try_(gbdt.predict, m2, Xq) if m2 else (None, 0, err)
            out["runs"].append(dict(model=lib, dev="cpu", load_s=round(t_load, 2), predict_s=round(t_pred, 2),
                                    rows=len(Xq), error=err or perr))
        try:
            import torch
            from phase2.sasrec import sasrec as S
            for dev in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
                path = os.path.join(d, "sasrec.pt")
                if not os.path.exists(path):
                    m0 = S.SASRec(a.items, maxlen=50, d=64); m0.exposure = True
                    m0.item_clicks = np.zeros(a.items); m0.history = []
                    S.save(m0, path)
                m, t_load, lerr = try_(S.load, path, torch.device(dev))
                if lerr:
                    raise RuntimeError(lerr)
                hist = [[(int(i), 0, 1) for i in np.random.default_rng(u).integers(0, a.items, 30)]
                        for u in range(a.users)]
                cand = np.random.default_rng(3).integers(0, a.items, (a.users, a.cands))
                m.eval()
                p, t_pred, perr = try_(S.score, m, hist, cand)
                out["runs"].append(dict(model="sasrec", dev=dev, load_s=round(t_load, 2), predict_s=round(t_pred, 2),
                                        users=a.users, cands=a.cands, error=perr))
        except Exception as e:  # noqa: BLE001
            out["runs"].append(dict(model="sasrec", error=f"{type(e).__name__}: {str(e)[:300]}"))
    for r in out["runs"]:
        print(json.dumps(r), flush=True)
    result(ok=all(r.get("error") is None for r in out["runs"]), **out)


def cmd_selftest(a):
    from phase2.sasrec import sasrec as S
    ok = S.gpu_selftest(verbose=True)
    result(step="selftest", ok=ok or not has_cuda(), bf16_selftest=ok, cuda=has_cuda())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env"); sub.add_parser("selftest")
    f = sub.add_parser("faiss"); f.add_argument("--n", type=int, default=1_000_000); f.add_argument("--d", type=int, default=64)
    g = sub.add_parser("gbdt"); g.add_argument("--rows", type=int, default=2_000_000)
    g.add_argument("--feats", type=int, default=120); g.add_argument("--rounds", type=int, default=500)
    g.add_argument("--libs", default="lgb,xgb,cat")
    g.add_argument("--devices", default="", help="comma list of cuda,cpu (default: both when CUDA is present)")
    i = sub.add_parser("infer"); i.add_argument("--users", type=int, default=100_000)
    i.add_argument("--cands", type=int, default=20); i.add_argument("--feats", type=int, default=120)
    i.add_argument("--items", type=int, default=20_000); i.add_argument("--rounds", type=int, default=300)
    a = ap.parse_args()
    try:
        {"env": cmd_env, "faiss": cmd_faiss, "gbdt": cmd_gbdt, "infer": cmd_infer, "selftest": cmd_selftest}[a.cmd](a)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        result(step=a.cmd, ok=False, error=f"{type(e).__name__}: {str(e)[:500]}")


if __name__ == "__main__":
    main()
