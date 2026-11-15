"""13:00 step 1: python make_r4_cfg.py ROUND_INPUT REF_PRED.csv OUT_cfg.json ['<round-3 settings json>']
Runs r3prep/r4_configs.py, drops dead cells, adds k6_alt*, m0.2_d0.1_altA and the day-0 hybrids (warm_early_h, needs the
c1597128 code / day0 base.zip). Order: ref first (sweep scores vs the first config)."""
import sys, json, subprocess
inp, refp, out = sys.argv[1:4]; extra = sys.argv[4:5]
R4 = "C:/ta/night-luka/phase2/r3prep/r4_configs.py"
subprocess.run([sys.executable, R4, inp, refp, out + ".base.json"] + extra, check=True)
c = json.load(open(out + ".base.json"))
for k in ["miss_m0.1_d0.1", "miss_m0.05_d0.2", "miss_m0.3_d0.1", "k12", "miss_m0.2_d0.2"]: c.pop(k, None)
ref = c["ref"]; B = {k: v for k, v in ref.items() if k not in ("warm_rule", "warm_m", "warm_d", "warm_a", "warm_b", "alt_hits",
                                                                  "warm_early_h", "warm_early_m", "warm_early_d")}
c["miss_m0.2_d0.05"] = dict(B, warm_rule="missdecay", warm_m=0.2, warm_d=0.05)
alts = {k: v["alt_hits"] for k, v in c.items() if k in ("altA", "altB")}
for nm, al in alts.items():
    c[f"k6_{nm}"] = dict(c["k6"], alt_hits=al)
    c[f"hyb36_{nm}"] = dict(ref, warm_rule="missdecay", warm_early_h=36.0, warm_early_m=0.2, warm_early_d=0.1, alt_hits=al)
if "altA" in alts: c["miss_m0.2_d0.1_altA"] = dict(c["miss_m0.2_d0.1"], alt_hits=alts["altA"])
c["hyb36"] = dict({k: v for k, v in ref.items() if k != "alt_hits"}, warm_rule="missdecay", warm_early_h=36.0, warm_early_m=0.2, warm_early_d=0.1)
c["hyb24"] = dict(c["hyb36"], warm_early_h=24.0)
if float(ref.get("warm_early_h", 0) or 0) > 0:      # round 3 shipped the day-0 rule: ref is already a hybrid
    c["no_early"] = {k: v for k, v in ref.items() if not k.startswith("warm_early")}
    print("NOTE: ref has warm_early_h =", ref["warm_early_h"], "-> missdecay grid configs inherit it (= hybrid early + that late m/d);"
          " 'hyb36*' may duplicate ref (diff 0); 'no_early' = ref without the day-0 rule (should LOSE if the rule holds on round 3)")
json.dump(c, open(out, "w"), indent=0); print(len(c), "configs ->", out, list(c))
