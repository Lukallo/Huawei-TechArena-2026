import os, time, json, numpy as np
M = os.environ.get("FAKE_MODE", "ok")
class Fake:
    def __init__(self, n): self.n_items = n; self.rng = np.random.default_rng(0)
    def candidates(self, hs, k):
        c = self.rng.integers(0, self.n_items, size=(len(hs), k))
        c[:, -3:] = -1
        return c
    def score(self, hs, cand):
        if M == "score_slow": time.sleep(1e4)
        if M == "score_raise": raise RuntimeError("fake score failure")
        if M == "score_raise_late" and self.rng.random() < 0.3: raise RuntimeError("fake late score failure")
        p = self.rng.random(cand.shape); p[cand < 0] = -np.inf
        return p
def load_native(mdir):
    if M == "load_raise": raise RuntimeError("fake load failure")
    if M == "load_slow": time.sleep(float(os.environ.get("FAKE_LOAD_S", "70")))
    return Fake(len(json.load(open(os.path.join(mdir, "item_ids.json")))))
