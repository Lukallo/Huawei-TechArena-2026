"""usage: python make_cut.py FULL_INPUT_DIR OUT_DIR CUT_EPOCH  (feedback t < CUT)"""
import json, os, shutil, sys
src, dst, cut = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(dst, exist_ok=True)
for f in ("catalog.csv", "x_pred.csv"): shutil.copy(os.path.join(src, f), os.path.join(dst, f))
n = k = 0
with open(os.path.join(src, "feedback.jsonl")) as fi, open(os.path.join(dst, "feedback.jsonl"), "w") as fo:
    for line in fi:
        n += 1
        if json.loads(line)["timestamp"] < cut: fo.write(line); k += 1
print(f"kept {k} of {n}")
