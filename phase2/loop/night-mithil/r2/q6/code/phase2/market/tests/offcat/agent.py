"""Test fixture: items outside the catalogue, unknown users, duplicates, bad propensities; 10 valid lines."""
import argparse, json
ap = argparse.ArgumentParser()
for k in ("--requests", "--history", "--feedback", "--out"):
    ap.add_argument(k)
a = ap.parse_args()
req = [json.loads(x) for x in open(a.requests)]
with open(a.out, "w") as f:
    for q in req[:10]:
        f.write(f"{q['user_id']},5,7.0,big\n")        # valid offer; propensity 7.0 is out of (0,1] -> stored as null
        f.write(f"{q['user_id']},6\n")                # duplicate user: ignored, counted invalid
    for q in req[10:40]:
        f.write(f"{q['user_id']},{10 ** 9}\n")        # not in catalogue
        f.write(f"{q['user_id']},-3\n")               # negative
    f.write("99999999,1\n")                            # unknown user
