# independent re-implementation of the documented rules; compare with a solution output. usage: indep.py DATA OUT.csv [BASE_OUT.csv]
import sys, json, csv, collections
D, OUT = sys.argv[1], sys.argv[2]
cat = collections.defaultdict(list)
for r in csv.DictReader(open(f"{D}/catalog.csv")):
    cat[r["itemID"]].append((float(r["valid_from"] or "-inf"), float(r["valid_to"] or "inf")))
def valid(i, t): return any(a <= t < b for a, b in cat.get(i, ()))
ev = collections.defaultdict(list); seen=set(); tmax = 0
for l in open(f"{D}/feedback.jsonl"):
    e = json.loads(l)
    if e["event_id"] in seen: continue
    seen.add(e["event_id"])
    ev[e["user_id"]].append((e["timestamp"], e["displayed_items"], e["clicked_item"])); tmax = max(tmax, e["timestamp"])
pc = collections.Counter(c for E in ev.values() for t, _, c in E if c and t >= tmax - 5 * 86400)
rank = [i for i, _ in pc.most_common()]
x = list(csv.DictReader(open(f"{D}/x_pred.csv")))
out = {}; rows = list(csv.DictReader(open(OUT)))
dup = len(rows) - len({r["rowid"] for r in rows}); out = {r["rowid"]: r["itemID"] for r in rows}
base = {r["rowid"]: r["itemID"] for r in csv.DictReader(open(sys.argv[3]))} if len(sys.argv) > 3 else None
n = collections.Counter(); bad = []
for r in x:
    u, t, rid = r["user_id"], float(r["timestamp"]), r["rowid"]
    o = out.get(rid)
    if o is None: n["missing"] += 1; continue
    if o not in cat: n["notcat"] += 1
    elif not valid(o, t): n["invalid"] += 1
    E = ev.get(u)
    if not E:
        n["new_rows"] += 1
        exp = next((i for i in rank if valid(i, t)), None)
        n["new_ok"] += (o == exp); n["new_rank0"] += (exp == rank[0])
        if o != exp: bad.append(("new", rid))
        continue
    c = collections.Counter(); s = collections.Counter(); since = {}; last = {}
    for k, (te, disp, ck) in enumerate(sorted(E, key=lambda z: z[0])):
        if te >= t: break
        for i in set(disp) | ({ck} if ck else set()):
            s[i] += 1
            if i in last and i != ck: since[i] += 1
        if ck: c[ck] += 1; last[ck] = k; since[ck] = 0
    best = None
    for i in c:
        if not valid(i, t): continue
        b = c[i] - 0.1 * (s[i] - c[i]); sc = (b / (1 + 0.1 * since[i]) if b > 0 else b, last[i])
        if best is None or sc > best[0]: best = (sc, i)
    if best is None:
        n["known_novalid"] += 1
        if base is not None: n["known_novalid_eq_base"] += (o == base[rid])
        continue
    n["warm_rows"] += 1; n["warm_ok"] += (o == best[1])
    if o != best[1]: bad.append(("warm", rid))
print("rows", len(rows), "dup", dup, dict(n)); print("mismatches", len(bad), bad[:2]); print("rank top3", [(i[-6:], pc[i], ) for i in rank[:3]])
