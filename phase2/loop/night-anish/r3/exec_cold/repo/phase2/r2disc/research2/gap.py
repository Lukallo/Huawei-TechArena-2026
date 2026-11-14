# Ratio-aware value of adding a fresh hit: per ROW (clicked or not) contribution = win - S*clicked  (S = our overall score level).
# Natural experiment: rows where the hit (never shown to the user before T, best first-exposure item known before T) is on the slate
# (someone added it) vs rows where it is not. Buckets: days since the user's last observed click (frozen at T), top click count.
import json, numpy as np, pandas as pd
R0=1736380800; S=0.55
cat=pd.read_csv('C:/Users/luka/Documents/Huawei/phase-2-round-1-input/catalog.csv').set_index('itemID')
vf=cat.valid_from.to_dict(); vt=cat.valid_to.to_dict()
ev=[json.loads(l) for l in open('C:/Users/luka/Documents/Huawei/phase-2-round-2-input/feedback.jsonl',encoding='utf-8')]
ev=[e for e in ev if e['timestamp']<R0+5*86400]; ev.sort(key=lambda e:(e['user_id'],e['timestamp']))
allrows=[]
for T in (2,3,4):
    cut=R0+T*86400; fe={}; test=[]; cur=None
    for e in ev:
        u=e['user_id']; t=e['timestamp']; c=e.get('clicked_item')
        if u!=cur: cur=u; st={}; snap=None; k=0; lc=None; shown_in=set()
        if t<cut:
            for it in e['displayed_items']:
                if it not in st and c and t>=R0 and st: x=fe.setdefault(it,[0,0]); x[0]+=(it==c); x[1]+=1
            for it in e['displayed_items']:
                s=st.setdefault(it,[0,0])
                if it==c: s[0]+=1; s[1]=t
            if c: lc=t
        else:
            if snap is None: snap={i:tuple(s) for i,s in st.items()}
            if any(s[0]>0 for s in snap.values()): test.append((u,t,k,c,e['displayed_items'],snap,lc,frozenset(shown_in)))
            shown_in.update(e['displayed_items']); k+=1
    hits=sorted(((w+3.0)/(n+20),i) for i,(w,n) in fe.items() if n>=30)[::-1][:2]
    for u,t,k,c,sl,snap,lc,shown_in in test:
        cand=[i for i,s in snap.items() if s[0]>0 and vf.get(i,0)<=t<vt.get(i,0)]
        if not cand or lc is None: continue
        ship=max(cand,key=lambda i:(snap[i][0],snap[i][1]))
        hit=next((i for h,i in hits if i not in snap and vf.get(i,0)<=t<vt.get(i,0)),None)
        if hit is None: continue
        on=hit in sl
        if on and hit in shown_in: continue          # keep FIRST in-round exposure of the hit only
        if (not on) and any(i in shown_in for h,i in hits): continue   # control rows: user not yet exposed to a hit in-round
        allrows.append(dict(T=T,u=u,on=on,clicked=int(bool(c)),hw=int(hit==c),fw=int(ship==c),gap=(cut-lc)/86400,rowgap=(t-lc)/86400,n=snap[ship][0],k=k))
d=pd.DataFrame(allrows); d.to_pickle('gap.pkl')
d['val']=np.where(d.on,d.hw,d.fw)-S*d.clicked
def rep(x,by,bins):
    x=x.assign(B=pd.cut(x[by],bins,right=False))
    out=[]
    for b,g in x.groupby('B',observed=False):
        a=g[g.on]; c=g[~g.on]
        if len(a)<5: continue
        out.append(dict(bucket=str(b),n_hit=len(a),n_ctrl=len(c),click_hit=100*a.clicked.mean(),click_ctrl=100*c.clicked.mean(),hitCTR=100*a.hw.mean(),
            F_wins_per_row_ctrl=100*c.fw.mean(),val_hit=100*a.val.mean(),val_ctrl=100*c.val.mean(),diff=100*(a.val.mean()-c.val.mean()),
            se=100*(a.val.var()/len(a)+c.val.var()/max(len(c),1))**.5))
    print(pd.DataFrame(out).round(1).to_string(index=False))
pd.set_option('display.width',250)
for T in (2,3,4):
    x=d[d['T']==T]; print('== T=%d rows %d (hit first-exposure rows %d)'%(T,len(x),x.on.sum()))
    print('by days since last observed click (frozen at T)'); rep(x,'gap',[0,1,2,4,100])
    print('by top click count'); rep(x,'n',[1,2,3,5,100])
x=d; print('== pooled T=2,3,4 (rows overlap across T; SEs too small by up to ~1.7x)')
print('gap x count==1'); rep(x[x.n==1],'gap',[0,1,2,4,100]); print('gap x count==2'); rep(x[x.n==2],'gap',[0,1,2,4,100]); print('gap x count>=3'); rep(x[x.n>=3],'gap',[0,1,2,4,100])
