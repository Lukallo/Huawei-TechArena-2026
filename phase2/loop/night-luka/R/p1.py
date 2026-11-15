from lib import *
print("reimpl agree", (base[warm].astype(object).values==r3[warm]).mean(), warm.sum(), "base", h0[ck].mean()*100)
hr=ev.hr.values; k=ev.k.values; uh=hr-ev.first_hr.values
for (m,d) in [(.2,.1)]:
    a=pick(md(m,d))
    score("full round m.2 d.1",mix(a,np.ones(len(ev),bool)))
    for X in (24,36,48): score(f"clock<{X}h",mix(a,hr<X))
    for K in (2,3,4,5,6,8): score(f"k<{K}",mix(a,k<K))
    for X in (12,24,36,48): score(f"user-clock<{X}h",mix(a,uh<X))
    for X in (36,):
        for K in (3,5): score(f"clock<{X} OR k<{K}",mix(a,(hr<X)|(k<K))); score(f"clock<{X} AND k<{K}",mix(a,(hr<X)&(k<K)))
# 2D table gain per changed row by k bucket x clock bucket
a=pick(md(.2,.1)); new=mix(a,np.ones(len(ev),bool)); ch=(new!=r3)&ck; d=((new==ci)&ck).astype(float)-h0
t=pd.DataFrame({"kb":pd.cut(k,[-1,1,3,5,8,14]),"hb":pd.cut(hr,[0,12,24,36,48,72,120]),"d":d,"ch":ch})[ch]
print((t.groupby(["kb","hb"],observed=True).d.agg(["mean","size"]).unstack(0).round(2)).to_string())
