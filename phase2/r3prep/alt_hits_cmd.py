"""Round-3 morning helper (laptop): derive alt_hits from the VM-built zip on the round's input, print the VM config command.
  python alt_hits_cmd.py MODEL_BASE_ZIP ROUND_INPUT [BASE_ZIP_NAME_ON_VM] [OUT_ZIP_NAME_ON_VM] [--early H]
  --early H: also put "warm_early_h": H in the printed config (day-0 rule; needs the tk_venue_r3b code)
Runs the zip with the round-3 config (no alt_hits), finds known users with no valid past click, takes the 2 items most
often offered to them, checks both are in the catalogue, and prints the one-line VM command that writes the config
WITH alt_hits. Round-2 check: +0.15 +- 0.05 (both halves +, either order). If anything looks off, ship without it."""
import sys, os, json, zipfile, tempfile, subprocess, pandas as pd
args = sys.argv[1:]; early = None
if "--early" in args:
    i = args.index("--early"); early = float(args[i + 1]); del args[i:i + 2]
zp, inp = args[0], args[1]
src = args[2] if len(args) > 2 else "model_r3base.zip"; dst = args[3] if len(args) > 3 else "model_r3.zip"
CFG = {"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round"}
if early: CFG["warm_early_h"] = int(early) if early == int(early) else early
d = tempfile.mkdtemp(prefix="alt_"); z2 = os.path.join(d, "m.zip")
zi = zipfile.ZipFile(zp); zo = zipfile.ZipFile(z2, "w", zipfile.ZIP_DEFLATED)
for n in zi.namelist(): zo.writestr(n, json.dumps({"settings": CFG}) if n == "config.json" else zi.read(n))
zo.close()
RUN = ("import sys,os,zipfile,tempfile,csv\nzp,data,out=sys.argv[1:4]\nd=tempfile.mkdtemp();zipfile.ZipFile(zp).extractall(d)\n"
       "sys.path.insert(0,d);os.chdir(d)\nimport solution\nw=csv.writer(open(out,'w',newline=''));w.writerow(['rowid','itemID'])\n"
       "[w.writerows(b) for b in solution.predict(data,batch_size=256)]\n")
open(os.path.join(d, "r.py"), "w").write(RUN); out = os.path.join(d, "p.csv")
r = subprocess.run([sys.executable, os.path.join(d, "r.py"), z2, inp, out], capture_output=True, text=True)
for l in r.stderr.splitlines():
    if "r3 rules" in l or "!!" in l or "Traceback" in l: print("LOG:", l)
p = pd.read_csv(out).set_index("rowid").itemID
fb = pd.read_csv(f"{inp}/feedback_long.csv"); x = pd.read_csv(f"{inp}/x_pred.csv")
cat = pd.read_csv(f"{inp}/catalog.csv").set_index("itemID")
print("rows", len(p), "unique per row ok:", p.index.is_unique)
clk = fb[fb.clicked == 1][["user_id", "itemID"]].drop_duplicates()
m = x[x.user_id.isin(set(fb.user_id))].merge(clk, on="user_id", how="left")
m["v"] = [(it in cat.index) and (cat.at[it, "valid_from"] <= t < cat.at[it, "valid_to"]) if isinstance(it, str) else False
          for it, t in zip(m.itemID, m.timestamp)]
hv = m.groupby("rowid").v.any(); nv = x[x.rowid.isin(hv[~hv].index)]
vc = nv.rowid.map(p).value_counts()
print("known users with no valid past click:", len(nv), "rows; picks there:"); print(vc.head(5).to_string())
top = vc.index[:2].tolist()
ok = len(top) == 2 and all(t in cat.index for t in top) and vc.iloc[:2].sum() >= 0.6 * len(nv)
print("alt_hits =", top, "| covers %.0f%% of those rows" % (100 * vc.iloc[:2].sum() / max(len(nv), 1)), "| OK" if ok else "| NOT OK -> ship without alt_hits")
if ok:
    cfg = dict(CFG, alt_hits=top)
    print("\nVM command (replaces step 4):\n")
    print("cd ~ && python -c \"import zipfile,json;s='%s';d='%s';zi=zipfile.ZipFile(s);zo=zipfile.ZipFile(d,'w',zipfile.ZIP_DEFLATED);"
          "[zo.writestr(i,json.dumps({'settings':%s}) if i.filename=='config.json' else zi.read(i.filename)) for i in zi.infolist()];"
          "zo.close();print('ok',d)\"" % (src, dst, json.dumps(cfg).replace('"', "'")))
