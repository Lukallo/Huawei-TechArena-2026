#!/usr/bin/env python3
"""P9 kept-json (box3, Marsellus 05:15): P7's member set with ONE member swapped. gate.py's pool() lets a kept entry override a pool
member of the same name, so NAME may be a kept member (e.g. box5_r18j40dk16s4 -> box5 R157) or a pool member (e.g. tsfx24g -> box4
F3PM24). Every file's md5 is asserted against the posted value.
  python box/work/autob/make_p9_kept.py OUT.json NAME VA:md5 VA_ROWS EV:md5 EV_ROWS
"""
import hashlib, json, sys
out, name, va, va_rows, ev, ev_rows = sys.argv[1:7]
def chk(spec):
    p, want = spec.split(":"); got = hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
    assert got == want, f"md5 {p}: {got} != {want}"; return p
va, ev = chk(va), chk(ev)
K = json.load(open("box/work/box3/repro/kept_combo14a_local.json"))
hit = [m for m in K if m["name"] == name]
W = json.load(open("adx/pool_rg/pool_r6_rg.json"))["weights"]
if hit:
    hit[0].update(val=va, val_rows=va_rows, ev=ev, ev_rows=ev_rows); print(f"kept member {name} swapped (w {hit[0]['w']})")
else:
    assert name in W, f"{name} is neither a kept nor a pool member"
    K.append(dict(name=name, w=W[name], val=va, val_rows=va_rows, ev=ev, ev_rows=ev_rows)); print(f"pool member {name} overridden (w {W[name]})")
json.dump(K, open(out, "w"), indent=1)
