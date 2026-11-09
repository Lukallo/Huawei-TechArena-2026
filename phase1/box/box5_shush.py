#!/usr/bin/env python3
"""J16 (box5): run ShushantaTUD/TechArena-Hackathon train_lgbm_mf_history.py (c5cc0a2) unchanged, plus a dump of its
eval feature matrix so its MF / two-tower sub-scores can be gated as separate families.

  python box/box5_shush.py --train T.csv --evaluation E.csv --out PRED.csv --model-out M.txt --feat-out F.npz [their args]

Calls their functions in the same order as their main() with their default arguments (J6 rule: only paths and threads
change). The only addition: write_predictions is replaced by an identical loop that also keeps each eval row's
feature vector (float32), saved as F.npz {X, rowid, names}.
"""
import argparse
import importlib.util
import sys
import time

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("shush", "box/ext/shushanta/train_lgbm_mf_history.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)

feat_out = None
if "--feat-out" in sys.argv:
    k = sys.argv.index("--feat-out"); feat_out = sys.argv[k + 1]; del sys.argv[k:k + 2]


def write_predictions_and_feats(np, evaluation_path, out_path, builder, booster, chunk_size):
    """Same output as their write_predictions; also returns the whole eval feature matrix."""
    t = time.time(); rows, rids = [], []
    with open(evaluation_path, newline="", encoding="utf-8") as f:
        reader = S.csv.DictReader(f); last_event = None; hi, ht = [], []
        for row in reader:
            if row["event_id"] != last_event:
                last_event = row["event_id"]
                hi = S.parse_json_array(row["history_item_ids"]); ht = S.parse_json_array(row["history_timestamps"])
            rows.append(np.asarray(builder.build(row, hi, ht), dtype=np.float32)); rids.append(row["rowid"])
    X = np.vstack(rows); del rows
    preds = booster.predict(X, num_iteration=booster.best_iteration if booster.best_iteration else None)
    with open(out_path, "w", newline="", encoding="utf-8") as out_f:
        w = S.csv.writer(out_f); w.writerow(["rowid", "predicted_probability"])
        for rid, p in zip(rids, preds):
            w.writerow([rid, f"{min(max(float(p), 0.0), 1.0):.8g}"])
    S.log(f"done: wrote {len(rids):,} predictions to {out_path} ({S.elapsed(t)})")
    if feat_out:
        np.savez(feat_out, X=X, rowid=np.array(rids), names=np.array(builder.names))
        S.log(f"saved eval features {X.shape} to {feat_out}")


S.write_predictions = write_predictions_and_feats
S.main()
