import csv, json, re, glob, os
def rd(p): return dict(list(csv.reader(open(p)))[1:])
def rowids(d): return [r['rowid'] for r in csv.DictReader(open(f'../../r0/franky/{d}/x_pred.csv'))]
xr = {}
for B in ('151', '153'):
    for f in sorted(glob.glob(f'logs/{B}_*.txt')):
        name = os.path.basename(f)[:-4]; d = 'd_r' + name.split('_d_r')[1]
        txt = open(f, encoding='utf-8', errors='replace').read()
        m = re.search(r'RESULT (\{.*\})', txt); res = json.loads(m.group(1)) if m else {}
        r3 = re.search(r"r3 rules: warm_rule '(\w*)' changed (\d+) rows, new_user_item rows (\d+)", txt)
        try: out = rd(f'out/{name}.csv'); ro = json.load(open(f'ro/{name}.json')); ref = rd(f'out/{B}_ok_{d}.csv')
        except Exception as e: print(name, 'MISSING', e); continue
        if d not in xr: xr[d] = rowids(d)
        ids = xr[d]
        rr = [(ids[i], k) for i, k in enumerate(ro or []) if k is not None]
        miss = sum(1 for i, k in rr if out.get(i) != k)
        mref = sum(1 for i, k in rr if out.get(i) != ref.get(i))
        print(f"{name}: rows {res.get('rows')} dup {res.get('dup')} off {res.get('off_cat')} inval {res.get('invalid')} miss {res.get('missing')} wall {res.get('wall')} | "
              f"rules {r3.groups() if r3 else None} | ro rows {len(rr)}, out!=ro {miss}, out!=main-path(ok) on ro rows {mref}")
