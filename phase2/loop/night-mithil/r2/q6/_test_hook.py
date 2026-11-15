# Q6 passive hook: records, per x_pred rowout, whether the pick source is lane A (model path, ro_key None) or not.
import json, os
OUT = os.environ.get("Q6_HOOK_OUT")
_rec = {}
def ranked(out, solver, idx):
    ro = getattr(solver, "ro_key", None)
    for j, r in enumerate(idx):
        r = int(r)
        lane_a = ro is None or ro[r] is None
        _rec[str(solver.x["rowout"][r])] = [int(lane_a), out[j][0] if out[j] else None]
    if OUT:
        json.dump(_rec, open(OUT, "w"))
    return out
