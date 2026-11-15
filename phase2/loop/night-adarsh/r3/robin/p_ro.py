import json, os
S = solution.Solver
_p = S._precompute_reoffer
def pp(self, evs):
    _p(self, evs)
    json.dump(self.ro_key, open(os.environ.get("RO_OUT", "ro.json"), "w"))
S._precompute_reoffer = pp
