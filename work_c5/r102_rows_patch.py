p = 'tools/loop/mg_r102_bb.py'; s = open(p, encoding='utf-8').read()
s = s.replace("#   MODE=val|final TAU=0 OUT=<npy> python tools/loop/mg_r102_bb.py",
"#   MODE=val|final TAU=0 OUT=<npy> python tools/loop/mg_r102_bb.py\n"
"# MODE=rows (R117 training frames): ROWS=<npy of train row indices, any order, 10 per event> CUT=<unix ts> -> column in ROWS order,\n"
"#   standardised with the SAME mean / sd as the MODE=val column (so 0.02 * col means the same offset as P4's R102 term).")
s = s.replace("CUT = T0 + (4 if MODE == 'val' else 7) * DAY", "CUT = int(os.environ['CUT']) if MODE == 'rows' else T0 + (4 if MODE == 'val' else 7) * DAY")
a = "if MODE == 'val':\n    ri = np.load"
assert s.count(a) == 1
s = s.replace(a, "if MODE == 'rows':\n    RR = np.load(os.environ['ROWS']).astype(np.int64).ravel(); sev = T['r_ev'][RR]; su, st = e_user[sev], e_ts[sev]\n    assert (st >= CUT).all(), 'ROWS must be events at or after CUT'\nelif MODE == 'val':\n    ri = np.load")
a = "if MODE == 'val':\n    col = np.repeat(z, 10)"
assert s.count(a) == 1
s = s.replace(a, "if MODE == 'rows':\n    col = z   # one value per row (its event's user rate)\nelif MODE == 'val':\n    col = np.repeat(z, 10)")
a = "col = ((col - col.mean()) / col.std()).astype(np.float32)"
assert s.count(a) == 1
s = s.replace(a, """if MODE == 'rows':   # standardise with the val column's constants (pool val rows at C4)
    mu_ref, sd_ref = float(os.environ.get('REF_MU', 'nan')), float(os.environ.get('REF_SD', 'nan'))
    assert np.isfinite(mu_ref) and np.isfinite(sd_ref), 'set REF_MU / REF_SD = the raw-probit mean / sd printed by MODE=val'
    col = ((col - mu_ref) / sd_ref).astype(np.float32)
else:
    print(f'raw probit column: REF_MU {col.mean():.6f} REF_SD {col.std():.6f}')
    col = ((col - col.mean()) / col.std()).astype(np.float32)""")
open(p, 'w', encoding='utf-8').write(s); print('ok')
