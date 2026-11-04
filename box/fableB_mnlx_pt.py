#!/usr/bin/env python3
"""marla R172b: box3_mnlx.py (r5b_slatenet_expo.py with env-path exposure inputs, unchanged recipe) + two opt-in knobs for twin
pretraining / fine-tuning, as pure source substitutions (the net, loss, schedule, seeds are untouched):
  SAVE_STATE=path  : after training, save the (EMA-)model state dict (the twin PRETRAIN run: DATA_DIR = the twin cache, EPOCHS=E_pre)
  INIT_STATE=path  : load that state dict into the freshly built SlateNet before training (the real FINE-TUNE run: shipped recipe)
  NO_LGB_PRINT=1   : skip the LightGBM comparison print when the cache has no pva file (twin caches)
  EXPO_TR=a.npy EXPO_VA=b.npy LOSS=mnl SEED=0 TAG=x DATA_DIR=<cache> CACHE_PRE=v_ [SAVE_STATE=..|INIT_STATE=..] python box/fableB_mnlx_pt.py val
Control = the same command without INIT_STATE (= the shipped member)."""
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(root, "r5b_slatenet_expo.py")).read()
for old, env in (('"data/r5b_expo_spec_tr.npy"', "EXPO_TR"), ('"data/r5b_expo_spec_va.npy"', "EXPO_VA"),
                 ('"data/r5b_expo_final_tr.npy"', "EXPO_TR"), ('"data/r5b_expo_final_ev.npy"', "EXPO_EV")):
    assert old in src, old
    src = src.replace(old, f'os.environ["{env}"]')
old = "    model = SlateNet(tr[0].shape[2], tr[4].shape[2])\n"
assert src.count(old) == 1, "model line"
src = src.replace(old, old + '    if os.environ.get("INIT_STATE"):\n        model.load_state_dict(torch.load(os.environ["INIT_STATE"], map_location="cpu")); print(f"INIT_STATE loaded from {os.environ[\'INIT_STATE\']}", flush=True)\n')
old = "    return (model if ema is None else ema.module), preds\n"
assert src.count(old) == 1, "return line"
src = src.replace(old, '    if os.environ.get("SAVE_STATE"):\n        torch.save((model if ema is None else ema.module).state_dict(), os.environ["SAVE_STATE"]); print(f"SAVE_STATE written to {os.environ[\'SAVE_STATE\']}", flush=True)\n' + old)
old = '        lg = np.load(lg_path)\n'
assert src.count(old) == 1, "lgb line"
src = src.replace(old, '        if os.environ.get("NO_LGB_PRINT") == "1":\n            print(f"SlateNet {roc_auc_score(yva, p):.5f} (no LightGBM print)"); sys.exit(0)\n' + old)
sys.argv = [os.path.join(root, "r5b_slatenet_expo.py")] + sys.argv[1:]
sys.path.insert(0, root)
exec(compile(src, "r5b_slatenet_expo.py+pt", "exec"), {"__name__": "__main__", "__file__": sys.argv[0]})
