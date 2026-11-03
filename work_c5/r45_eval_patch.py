p = 'tools/loop/mg_r45_langevin_real.py'; s = open(p, encoding='utf-8').read()
a = "hu = np.repeat(eu, np.diff(hoff)); hk = hts < CUT"
assert s.count(a) == 1
b = """hu = np.repeat(eu, np.diff(hoff))
if int(os.environ.get('EVAL', 0)):   # final-cut chains (CUT = c7): add the eval events' own history clicks (eval-only users)
    E_ = np.load(f'{D_}/eval.npz'); hu = np.r_[hu, np.repeat(E_['e_user'].astype(np.int64), np.diff(E_['h_off']))]
    hitem = np.r_[hitem, E_['h_item'].astype(np.int64)]; hts = np.r_[hts, E_['h_ts']]
    log(f"EVAL=1: + {len(E_['h_item']):,} eval history entries")
hk = hts < CUT"""
open(p, 'w', encoding='utf-8').write(s.replace(a, b)); print('ok')
