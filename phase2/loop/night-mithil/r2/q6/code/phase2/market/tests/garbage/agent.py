"""Test fixture: writes junk (binary, wrong columns, floats, NaN, empty lines)."""
import argparse, json
ap = argparse.ArgumentParser()
for k in ("--requests", "--history", "--feedback", "--out"):
    ap.add_argument(k)
a = ap.parse_args()
req = [json.loads(x) for x in open(a.requests)]
with open(a.out, "wb") as f:
    f.write(b"\x00\xff\xfegarbage\n\nuser,item\n")
    f.write(f"{req[0]['user_id']}\n".encode())                  # one column
    f.write(f"{req[1]['user_id']},3.5\n".encode())              # float item
    f.write(f"abc,{req[2]['user_id']}\n".encode())
    f.write(f"{req[3]['user_id']},nan,0.5,x\n".encode())
    f.write(b"\xe2\x82\xac,\xe2\x82\xac\n")
