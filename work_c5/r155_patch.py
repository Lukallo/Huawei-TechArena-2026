p = 'tools/loop/mg_r101_f24pp.py'; s = open(p, encoding='utf-8').read()
a = "        if WANY != 1:   # R138"
assert s.count(a) == 1
s = s.replace(a, "        if AGET:   # R155: per-event age weight exp((C4 - t_e) / AGET h) (AGET > 0: older events count more), mean 1 over all pre-cut events\n"
  "            lle = lle * torch.from_numpy(AGEW[e0:e1])[:, None]\n" + a)
a = "CUA = float(os.environ.get('CUA', 0)); "
s = s.replace(a, a + "AGET = float(os.environ.get('AGET', 0)); AGEW = np.exp((C4 - T['e_ts'][pe]) / 3600. / AGET) if AGET else None; AGEW = (AGEW / AGEW.mean()).astype(np.float32) if AGET else None; ", 1)
s = s.replace("(f'_jbua{JBUA:g}' if JBUA else '') + (f'_{BUZ}'", "(f'_jbua{JBUA:g}' if JBUA else '') + (f'_aget{AGET:g}' if AGET else '') + (f'_{BUZ}'")
open(p, 'w', encoding='utf-8').write(s); print('ok')
