"""exit 0 if a r6_team_greedy.py log passes the keep gate: cand vs base mean >= +0.00005 and >= 3/4 folds > 0"""
import re, sys
t = open(sys.argv[1]).read(); m = re.search(r"cand vs base ([+-][0-9.]+) folds .*\((\d)/4 > 0\)", t)
ok = bool(m) and float(m.group(1)) >= 5e-5 and int(m.group(2)) >= 3
print(sys.argv[1], m.group(0) if m else "no result", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
