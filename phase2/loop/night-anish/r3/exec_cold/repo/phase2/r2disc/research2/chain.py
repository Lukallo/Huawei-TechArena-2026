# Commit-vs-rotate for an item WE add: Markov chain on (clicks, exposures since last click / total exposures if never clicked).
# Tables from all pooled data (online states). Output = expected win share (on clicked slates) of the j-th consecutive offer.
import json, numpy as np
ev=[json.loads(l) for l in open('C:/Users/luka/Documents/Huawei/phase-2-round-2-input/feedback.jsonl',encoding='utf-8')]
ev.sort(key=lambda e:(e['user_id'],e['timestamp']))
R0=1736380800
NC=6; NE=11
def tables(only_round=True, newusers=None):
    W=np.zeros((NC,NE,2)); Q=np.zeros((NC,NE,2)); cur=None
    for e in ev:
        u=e['user_id']; t=e['timestamp']; c=e.get('clicked_item')
        if u!=cur: cur=u; st={}; pre=(t<R0)
        use=(t>=R0 or not only_round) and (newusers is None or (newusers==(not pre)))
        for it in e['displayed_items']:
            s=st.get(it,(0,0))
            a,b=min(s[0],NC-1),min(s[1],NE-1)
            if use:
                Q[a,b,0]+=(it==c); Q[a,b,1]+=1
                if c: W[a,b,0]+=(it==c); W[a,b,1]+=1
        for it in e['displayed_items']:
            s=st.get(it,(0,0)); st[it]=(s[0]+1,0) if it==c else (s[0],s[1]+1)
    return W,Q
def sm(M,m=10):
    out=np.zeros(M.shape[:2])
    for a in range(NC):
        for b in range(NE):
            prior=M[a,b-1,0]/max(M[a,b-1,1],1) if b>0 else M[a,:,0].sum()/max(M[a,:,1].sum(),1)
            out[a,b]=(M[a,b,0]+m*(out[a,b-1] if b>0 else prior))/(M[a,b,1]+m)
    return out
for label,nu in (('all users, round-1 pooled slates',None),('users new in round 1',True),('users with pre-round history',False)):
    W,Q=tables(True,nu); Wt,Qt=sm(W),sm(Q)
    print('==',label)
    print(' never-clicked win share by prior exposures 0..7:',(100*Wt[0,:8]).round(1).tolist(),' n',W[0,:8,1].astype(int).tolist())
    print(' never-clicked CTR by prior exposures 0..7      :',(100*Qt[0,:8]).round(1).tolist())
    print(' 1-click win share by expo since click 0..5     :',(100*Wt[1,:6]).round(1).tolist())
    d={(0,0):1.0}; traj=[]; habit=[]
    for j in range(15):
        traj.append(sum(p*Wt[a,b] for (a,b),p in d.items())); habit.append(sum(p for (a,b),p in d.items() if a>0))
        d2={}
        for (a,b),p in d.items():
            q=Qt[a,b]
            for s2,p2 in (((min(a+1,NC-1),0),p*q),((a,min(b+1,NE-1)),p*(1-q))): d2[s2]=d2.get(s2,0)+p2
        d=d2
    print(' COMMIT: expected win share of the j-th consecutive offer, j=1..15:',(100*np.array(traj)).round(1).tolist())
    print(' share of users who have clicked it by then:',(100*np.array(habit)).round(0).tolist())
    print(' mean over 15 rows %.1f ; a fresh item must have first-exposure win share above the row value to be worth rotating in'%(100*np.mean(traj)))
