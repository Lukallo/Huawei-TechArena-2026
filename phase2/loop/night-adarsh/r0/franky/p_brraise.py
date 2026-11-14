import sys, types
m = types.ModuleType("bestresp")
def pick(*a, **k): raise RuntimeError("fake bestresp failure")
m.pick = pick
sys.modules["bestresp"] = m
