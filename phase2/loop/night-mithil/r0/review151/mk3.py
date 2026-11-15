import csv, json, os, collections, shutil
S="/home/user/ta/data/r2in"; O="dry3"; os.makedirs(O, exist_ok=True); SH=432000
ev=collections.OrderedDict()
for r in csv.DictReader(open("/home/user/ta/data/r2lab/phase-2-round-2-labels.csv")):
    t=int(r["timestamp"])
    if t<1736812800: continue
    e=ev.setdefault(r["event_id"],{"clicked_item":None,"displayed_items":[],"event_id":r["event_id"],"timestamp":t,"user_id":r["user_id"]})
    e["displayed_items"].append(r["itemID"])
    if r["clicked"]=="1": e["clicked_item"]=r["itemID"]
with open(f"{O}/feedback.jsonl","w") as f:
    for l in open(f"{S}/feedback.jsonl"): f.write(l)
    for e in ev.values(): f.write(json.dumps(e)+"\n")
print("r2 events", len(ev))
with open(f"{O}/x_pred.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["rowid","user_id","timestamp"])
    for i,r in enumerate(csv.DictReader(open(f"{S}/x_pred.csv"))):
        u=r["user_id"] if i%7 else "usr_new3_"+r["user_id"][-8:]   # 1/7 of rows -> brand-new users
        w.writerow([r["rowid"],u,int(r["timestamp"])+SH])
with open(f"{O}/catalog.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["itemID","valid_from","valid_to"])
    for r in csv.DictReader(open(f"{S}/catalog.csv")):
        w.writerow([r["itemID"],int(r["valid_from"])+SH,int(r["valid_to"])+SH])
