"""fm-discoverer round 7, F26 diagnostic: do integer item / user ids carry generation-order structure (neighbouring ids
with similar taste vectors)? Label-free: joint MAP b14 vectors fitted on ts < C4. Peak < 0.3 GB."""
import os, numpy as np
R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
U = np.load(f"{R}/data/fm_b2_joint_b14_U.npy"); V = np.load(f"{R}/data/fm_b2_joint_b14_V.npy")
rng = np.random.default_rng(0)
for nm, X in (("item", V), ("user", U)):
    n = np.linalg.norm(X, axis=1); ok = n > 0.9; Xn = X / np.maximum(n, 1e-9)[:, None]
    for lag in (1, 2, 10, 100):
        a = (Xn[:-lag] * Xn[lag:]).sum(1); m = ok[:-lag] & ok[lag:]
        print(f"{nm} id lag {lag:3d}: mean cos {a[m].mean():+.5f} (se {a[m].std() / np.sqrt(m.sum()):.5f}), mean |cos| {np.abs(a[m]).mean():.5f}, n {m.sum()}")
    r = rng.permutation(len(Xn)); a = (Xn * Xn[r]).sum(1); m = ok & ok[r]
    print(f"{nm} random pairs : mean cos {a[m].mean():+.5f}, mean |cos| {np.abs(a[m]).mean():.5f}")
    k = np.arange(len(Xn)) // 1000; cm = np.array([Xn[(k == j) & ok].mean(0) for j in range(k.max() + 1)])
    print(f"{nm} 1000-id block centroid norm mean {np.linalg.norm(cm, axis=1).mean():.4f} (iid expectation ~{1 / np.sqrt(1000):.4f})")
