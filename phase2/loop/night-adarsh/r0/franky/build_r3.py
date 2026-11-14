"""Synthetic round-3 input from the round-2 input (safety tests only; slates/clicks are simulated, not labels).
python build_r3.py OUT_DIR [--x2]   (--x2: also append a second copy of every pre-r2 event, new event_ids, ts -14 d)
- catalog: round-2 catalogue, every window shifted +5 d (round-3 window [1737244800, 1737676800))
- x_pred: round-2 rows, timestamps +5 d, rowids r3_*
- feedback: round-2 feedback + one simulated pooled event per round-2 x_pred row (displayed = our submitted r2 item
  + up to 3 items from the user's latest earlier pooled slate; click 80 %: a past-clicked displayed item if any
  (60 %), else uniform over the slate)
- own_prev_fresh.json: own_prev (round 1) + {synthetic r2 event_id: our r2 item}"""
import sys, os, csv, json, random, shutil
out = sys.argv[1]; x2 = "--x2" in sys.argv
SH = 432000
R2 = "C:/ta/night-adarsh/phase2/loop/night-adarsh/r0/franky/d_r2"
os.makedirs(out, exist_ok=True)
rnd = random.Random(7)
with open(f"{R2}/catalog.csv", newline="") as fi, open(f"{out}/catalog.csv", "w", newline="") as fo:
    r = csv.DictReader(fi); w = csv.writer(fo); w.writerow(["itemID", "valid_from", "valid_to"])
    for row in r:
        w.writerow([row["itemID"], int(row["valid_from"]) + SH, int(row["valid_to"]) + SH])
ours = dict(csv.reader(open("C:/ta/data/r2ours/r2_ours_submitted_model_r2riv.csv")))
xp = list(csv.DictReader(open(f"{R2}/x_pred.csv", newline="")))
with open(f"{out}/x_pred.csv", "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["rowid", "user_id", "timestamp"])
    for row in xp:
        w.writerow([row["rowid"].replace("r2_", "r3_"), row["user_id"], int(row["timestamp"]) + SH])
last, clicked = {}, {}
lines = open(f"{R2}/feedback.jsonl").read().splitlines()
for l in lines:
    e = json.loads(l)
    if e["timestamp"] >= 1736380800:
        last[e["user_id"]] = e["displayed_items"]
    if e.get("clicked_item"):
        clicked.setdefault(e["user_id"], set()).add(e["clicked_item"])
own = json.load(open("C:/ta/night-adarsh/venue/solution/own_prev.json"))
new_own = dict(own)
with open(f"{out}/feedback.jsonl", "w") as fo:
    for l in lines:
        fo.write(l + "\n")
    if x2:
        for l in lines:
            e = json.loads(l); e["event_id"] = "dup_" + e["event_id"]; e["timestamp"] -= 14 * 86400
            fo.write(json.dumps(e) + "\n")
    for k, row in enumerate(xp):
        u, t, o = row["user_id"], int(row["timestamp"]), ours[row["rowid"]]
        riv = [i for i in last.get(u, []) if i != o]
        rnd.shuffle(riv)
        sl = [o] + riv[:3]
        rnd.shuffle(sl)
        c = None
        if rnd.random() < 0.8:
            pc = [i for i in sl if i in clicked.get(u, ())]
            c = rnd.choice(pc) if pc and rnd.random() < 0.6 else rnd.choice(sl)
        eid = f"tevt_syn{k:07d}"
        new_own[eid] = o
        last[u] = sl
        fo.write(json.dumps({"clicked_item": c, "displayed_items": sl, "event_id": eid, "timestamp": t, "user_id": u}) + "\n")
json.dump(new_own, open(f"{out}_own_prev_fresh.json", "w"), separators=(",", ":"))
cfg = json.load(open(f"{R2}/round_config.json")); cfg["round_id"] = 3; cfg["window"] = [1737244800, 1737676800]
json.dump(cfg, open(f"{out}/round_config.json", "w"), indent=2)
print("done", out, len(new_own))
