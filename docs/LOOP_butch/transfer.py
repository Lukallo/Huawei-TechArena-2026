import sys; sys.path.insert(0, "/root/w/s")
import numpy as np
from wauc import *
from scipy.stats import rankdata
# (A, B, public delta A-B, honest delta posted, offset type)
P = [("box2_combo9_va.npy", "box2_combo8_va.npy", 0.832334-0.832342, None, "blend"),
     ("box2_combo10bag4_va.npy", "box2_combo8_va.npy", -0.000031, None, "blend(bag)"),
     ("box2_combo13s_va.npy", "box2_combo8_va.npy", 0.000203, None, "blend"),
     ("box2_combo14a_va.npy", "box2_combo13s_va.npy", 0.000076, 0.0001, "blend+f24 (user posterior)"),
     ("box2_combo14b_va.npy", "box2_combo14a_va.npy", -0.000001, 0.00002, "blend"),
     ("box2_PROBE_P1_va.npy", "box2_combo14a_va.npy", -0.000006, None, "user posterior (tempered f24 swap)"),
     ("box2_PROBE_P2_va.npy", "box2_combo14a_va.npy", 0.000043, 0.00003, "event-level rate (R102)"),
     ("box2_PROBE_P3_va.npy", "box2_PROBE_P2_va.npy", -0.000009, None, "user posterior (tempered f24 swap)"),
     ("box2_PROBE_P4_va.npy", "box2_PROBE_P2_va.npy", 0.000083, 0.00004, "softmax output (r95 split)"),
     ("box2_PROBE_P5_va.npy", "box2_PROBE_P4_va.npy", 0.000036, 0.00002, "user posterior (W6b)"),
     ("box2_PROBE_P6_va.npy", "box2_PROBE_P5_va.npy", -0.000016, 0.000042, "within-slate interaction (s2pt)")]
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
one = np.ones(E); rows = []
cache = {}
def S(n):
    if n not in cache: cache[n] = Sc(ld(n))
    return cache[n]
for a, b, pub, hon, typ in P:
    A, Bs = S(a), S(b); dfull = A.auc(one) - Bs.auc(one)
    d30 = np.array([A.auc(w) - Bs.auc(w) for w in subsets(B, 0.3, 1)])
    # public noise of the delta relative to the population (eval public ~15,882 events vs 30% val 14,372)
    sd = (d30 - dfull).std() * np.sqrt(14372 / 15882)
    ref = hon if hon is not None else dfull
    rows.append((a.replace("_va.npy", ""), b.replace("_va.npy", ""), typ, dfull, hon, pub, sd, (pub - ref) / sd))
    print(f"{rows[-1][0]:22s} vs {rows[-1][1]:20s} | {typ:34s} | val(in-sample) {dfull:+.6f} honest {hon if hon is not None else float('nan'):+.6f} public {pub:+.6f} | pub-noise sd {sd:.6f} | z {(pub-ref)/sd:+.2f}", flush=True)
import pandas as pd
pd.DataFrame(rows, columns=["A", "B", "type", "val_insample", "honest", "public", "pub_noise_sd", "z_pub_vs_honest"]).to_csv("/root/w/transfer.tsv", sep="\t", index=False, float_format="%.6f")
