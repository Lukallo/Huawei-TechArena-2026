"""Test fixture: writes offers for the first half of the requests (last line without newline), then hangs."""
import argparse, json, time
ap = argparse.ArgumentParser()
for k in ("--requests", "--history", "--feedback", "--out"):
    ap.add_argument(k)
a = ap.parse_args()
req = [json.loads(x) for x in open(a.requests)]
with open(a.out, "w") as f:
    f.write("user_id,item_id\n")
    for q in req[: len(req) // 2]:
        f.write(f"{q['user_id']},{q['history_item_ids'][-1] if q['history_item_ids'] else 0}\n")
    f.write(f"{req[-1]['user_id']},12")          # cut mid-line: must not count
    f.flush()
    time.sleep(3600)
