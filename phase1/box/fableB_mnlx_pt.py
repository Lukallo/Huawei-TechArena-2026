#!/usr/bin/env python3
"""marla R172b: box3_mnlx.py (r5b_slatenet_expo.py with env-path exposure inputs, unchanged recipe) + two opt-in knobs for twin
pretraining / fine-tuning, as pure source substitutions (the net, loss, schedule, seeds are untouched):
  SAVE_STATE=path  : after training, save the (EMA-)model state dict (the twin PRETRAIN run: DATA_DIR = the twin cache, EPOCHS=E_pre)
  INIT_STATE=path  : load that state dict into the freshly built SlateNet before training (the real FINE-TUNE run: shipped recipe)
  NO_LGB_PRINT=1   : skip the LightGBM comparison print when the cache has no pva file (twin caches)
  MODE pretrain    : python box/fableB_mnlx_pt.py pretrain  -> trains on {PRE}Xtr/ytr/Rtr + EXPO_TR ONLY (no val block: a cut-matched twin has no
                     events >= its cut), saves SAVE_STATE, exits; REAL_COLS=<real cache cols.txt> asserts identical column lists; INIT_META=<text>
                     is logged with the state md5 at load (strict=True)
  EXPO_TR=a.npy EXPO_VA=b.npy LOSS=mnl SEED=0 TAG=x DATA_DIR=<cache> CACHE_PRE=v_ [SAVE_STATE=..|INIT_STATE=..] python box/fableB_mnlx_pt.py val
PAIRED CONTROL = a RE-RUN of this same script with INIT_STATE unset (same box / seeds / env) — NOT the shipped member file (that is only the
decision line of the true-swap gate). Known, declared: prep() standardises by each cache's own stats, so the fine-tune sees slightly
re-normalised inputs vs the twin pretrain; fine-tuning absorbs it and the control is unaffected."""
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
src = src.replace(old, old + '    if os.environ.get("INIT_STATE"):\n        import hashlib as _h; _sd = torch.load(os.environ["INIT_STATE"], map_location="cpu"); model.load_state_dict(_sd, strict=True)\n        print(f"INIT_STATE loaded (strict) from {os.environ[\'INIT_STATE\']} md5 {_h.md5(open(os.environ[\'INIT_STATE\'], \'rb\').read()).hexdigest()[:8]} meta {os.environ.get(\'INIT_META\', \'-\')} ({sum(v.numel() for v in _sd.values()):,} params)", flush=True)\n')
old = "    return (model if ema is None else ema.module), preds\n"
assert src.count(old) == 1, "return line"
src = src.replace(old, '    if os.environ.get("SAVE_STATE"):\n        torch.save((model if ema is None else ema.module).state_dict(), os.environ["SAVE_STATE"]); print(f"SAVE_STATE written to {os.environ[\'SAVE_STATE\']}", flush=True)\n' + old)
old = '        lg = np.load(lg_path)\n'
assert src.count(old) == 1, "lgb line"
src = src.replace(old, '        if os.environ.get("NO_LGB_PRINT") == "1":\n            print(f"SlateNet {roc_auc_score(yva, p):.5f} (no LightGBM print)"); sys.exit(0)\n' + old)
old = 'if __name__ == "__main__":\n    if MODE == "val":\n'
assert src.count(old) == 1, "main"
src = src.replace(old, '''if __name__ == "__main__":
    if MODE == "pretrain":   # marla R172b (mia 15:46 (1)): TRAINING FRAMES ONLY on a twin cache (the twin has no events >= its cut), no val, no scoring
        import json as _j; _tc = int(os.environ.get("TWIN_CUT", _j.load(open(f"{DATA}/r6_twin3.json"))["cut"] if os.path.exists(f"{DATA}/r6_twin3.json") else 0))
        assert _tc > 0 and int(T["e_ts"].max()) < _tc, f"pretrain data {DATA} is not a cut-matched twin (e_ts.max {int(T['e_ts'].max())} vs cut {_tc})"   # mia 15:49 (b)
        print(f"PRETRAIN twin cut {_tc} ({len(T['e_ts']):,} events, all < cut)", flush=True)
        Xtr, stats = prep(np.load(f"{DATA}/{PRE}Xtr.npy", mmap_mode="r")); ytr = np.load(f"{DATA}/{PRE}ytr.npy")
        if os.environ.get("REAL_COLS"):
            assert open(f"{DATA}/{PRE}cols.txt").read() == open(os.environ["REAL_COLS"]).read(), "twin cache columns != the real cache columns"
        Etr, es = prep(np.load(os.environ["EXPO_TR"]))
        tr = event_tensors(T, np.load(f"{DATA}/{PRE}Rtr.npy"), Xtr, Etr); del Xtr
        assert os.environ.get("SAVE_STATE"), "pretrain mode needs SAVE_STATE"
        print(f"PRETRAIN on {DATA} ({len(ytr) // 10:,} events, {EPOCHS} epochs) -> {os.environ[\'SAVE_STATE\']}", flush=True)
        model, _ = train(tr, ytr); sys.exit(0)
    if MODE == "val":
''')
sys.argv = [os.path.join(root, "r5b_slatenet_expo.py")] + sys.argv[1:]
sys.path.insert(0, root)
exec(compile(src, "r5b_slatenet_expo.py+pt", "exec"), {"__name__": "__main__", "__file__": sys.argv[0]})
