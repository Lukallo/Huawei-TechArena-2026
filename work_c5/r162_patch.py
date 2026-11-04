p = 'tools/loop/mg_r101_f24pp.py'; s = open(p, encoding='utf-8').read()
a = "_ze = (_ze - _ze.mean()) / _ze.std(); Bu = "
assert s.count(a) == 1
s = s.replace(a, "_ze = (_ze - _ze.mean()) / _ze.std(); BUCL = os.environ.get('BUCL'); _ze = np.minimum(_ze, float(BUCL)) if BUCL else _ze; Bu = ")   # R162: one-sided (only light users get a lower beta)
a = "_zj = (_zj - _zj.mean()) / _zj.std(); Bj = "
assert s.count(a) == 1
s = s.replace(a, "_zj = (_zj - _zj.mean()) / _zj.std(); _zj = np.minimum(_zj, float(os.environ['BUCL'])) if os.environ.get('BUCL') else _zj; Bj = ")
a = "JBUA = float(os.environ.get('JBUA', 0))"
s = s.replace("+ (f'_jlw{JLW:g}' if JLW != 1 else '') + (f'_jbua{JBUA:g}' if JBUA else '') + (f'_cut{C4}'", "+ (f'_jlw{JLW:g}' if JLW != 1 else '') + (f'_jbua{JBUA:g}' if JBUA else '') + (f\"_cl{os.environ['BUCL']}\" if os.environ.get('BUCL') and JBUA else '') + (f'_cut{C4}'")
s = s.replace("(f'_buap{BUAP}' if BUAP else '')", "(f'_buap{BUAP}' if BUAP else '') + (f'_cl{BUCL}' if BUCL else '')")
open(p, 'w', encoding='utf-8').write(s); print('ok')
