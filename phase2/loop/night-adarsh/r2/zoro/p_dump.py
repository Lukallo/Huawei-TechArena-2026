import json, os
S = solution.Solver
_b = S._bestresp
def bb(self, files):
    _b(self, files)
    json.dump({str(k): v for k, v in self.br.items()}, open(os.environ.get("BR_OUT", "br.json"), "w"))
    json.dump(self.ro_key, open(os.environ.get("RO_OUT", "ro.json"), "w"))
S._bestresp = bb
