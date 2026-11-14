"""Policies over candidate tuples (item, c, s, lastk, since, dec, pshows, fpool, beat, lost)."""
def m2key(x): return (x[1], x[3])
def mode2(C): return max(C, key=m2key)

def scoreA(a, b): return lambda x: (x[1] + a) / (x[2] + b)
def scoreB(wm, ws):
    def f(x):
        base = x[1] - wm * (x[2] - x[1])
        return base / (1 + ws * x[4]) if base > 0 else base
    return f

def argmax_score(sc, tie):   # tie: 'A' -> more clicks then recent; 'B' -> recent
    if tie == 'A': return lambda C: max(C, key=lambda x: (round(sc(x), 10), x[1], x[3]))
    return lambda C: max(C, key=lambda x: (round(sc(x), 10), x[3]))

def guarded(sc, tie, margin):
    base = argmax_score(sc, tie)
    def p(C):
        m = mode2(C); a = base(C)
        return a if sc(a) - sc(m) > margin else m
    return p

def polC(C):
    m = mode2(C)
    return max(C, key=lambda x: (x[1] + (x[8][m[0]] - x[9][m[0]] if x[0] != m[0] else 0), x[3]))

def polD(thr): return lambda C: max(C, key=lambda x: (x[1], x[7] > thr, x[5], x[3]))
def polE(C): return max(C, key=lambda x: (x[1], x[5], x[3]))

def policies():
    P = {'M2': mode2, 'C_h2h': polC, 'E_tiedecay95': polE}
    for thr in (0.5, 0.7, 0.9): P[f'D_cons{thr}'] = polD(thr)
    for a, b in [(1, 6), (1, 10), (1, 14), (1, 20), (1, 30), (2, 14), (2, 20), (2, 30), (3, 30), (0.5, 10)]:
        P[f'A({a},{b})'] = argmax_score(scoreA(a, b), 'A')
    for wm in (0.05, 0.1, 0.2):
        for ws in (0, 0.1, 0.2):
            P[f'B({wm},{ws})'] = argmax_score(scoreB(wm, ws), 'B')
    for mg in (0.01, 0.02, 0.04, 0.06, 0.1, 0.15):
        P[f'Ag(1,14)>{mg}'] = guarded(scoreA(1, 14), 'A', mg)
    for mg in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
        P[f'Bg(.1,.1)>{mg}'] = guarded(scoreB(0.1, 0.1), 'B', mg)
    return P
