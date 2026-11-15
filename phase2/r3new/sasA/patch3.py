s=open('solution.py',encoding='utf-8').read()
a="""                    row = sc[j].copy(); row[~avail] = -1e30; recs[r.rowid] = cat_items[row.argmax()]"""
b="""                    row = sc[j].copy(); row[~avail] = -1e30; recs[r.rowid] = cat_items[row.argmax()]
                    TOP[r.rowid] = cat_items[np.argpartition(-row, 50)[:50]]"""
assert s.count(a)==1; s=s.replace(a,b)
a2="    xr = list(xp.itertuples(index=False)); recs = {}"
assert s.count(a2)==1; s=s.replace(a2,a2+"; TOP = {}")
a3="""    out, seen = [], set()"""
s=s.replace(a3,"""    import pickle, os; pickle.dump(TOP, open(os.environ['SAS_TOP'], 'wb'))\n"""+a3)
open('solution_dump.py','w',encoding='utf-8',newline='\n').write(s)
