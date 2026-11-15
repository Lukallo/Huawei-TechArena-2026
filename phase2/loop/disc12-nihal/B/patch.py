s=open('a4.py').read()
s=s.replace("top = it.sort_values('lpop', ascending=False).itemID.head(15).tolist()","top = list(dict.fromkeys(it.sort_values('lpop', ascending=False).itemID.head(15).tolist() + it.sort_values('gpop', ascending=False).itemID.head(15).tolist()))")
s=s.replace("cold = c.lpop - 1e9","cold = c.gpop * 1e3 + c.lpop - 1e9  # cold = most game clicks (then logging clicks); same for every rule")
s=s.replace("    V['L1 most recent'] = np.where(w, mrs, cold)\n","    V['L1 most recent'] = np.where(w, mrs, cold)\n    V['L1B shipped r3c (burnt skip)'] = np.where(w, mrs + np.where(c.aft > 0, 0, 1e9), cold)\n")
s=s.replace("    return V\n","""    num = cc - .1 * (sh - cc); mdsc = np.where(num > 0, num / (1 + .1 * c.aft), num)
    for thr in (0.0, 0.5, 0.8):
        V[f'MD, ->cold if sc<={thr}'] = np.where(w & (mdsc > thr), mdsc * 1e7 + mrs, np.where(w, cold - 1e6 + mdsc, cold))
    return V
""")
s=s.replace("for ref in ('L1 most recent', 'MD m.1 d.1 (team)'):","for ref in ('L1B shipped r3c (burnt skip)', 'MD m.1 d.1 (team)'):")
s=s.replace("{k:20s}","{k:30s}")
open('a4.py','w').write(s)
