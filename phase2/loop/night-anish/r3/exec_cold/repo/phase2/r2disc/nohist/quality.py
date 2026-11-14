import pandas as pd, numpy as np, collections, warnings
warnings.filterwarnings('ignore'); pd.set_option('display.width',250)
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
I2='C:/Users/luka/Documents/Huawei/phase-2-round-2-input/'; I1='C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0=1736380800; R1=1736812800
ev=pd.read_pickle(S+'r2policy/ev.pkl')
c2=pd.read_csv(I2+'catalog.csv').set_index('itemID'); c1=pd.read_csv(I1+'catalog.csv').set_index('itemID')
nopre={u for u,E in ev.items() if not any(e[3]==0 for e in E)}
rows=[]
for u,E in ev.items():
    ns=collections.Counter(); nc=collections.Counter(); k=0
    for e in E:
        if e[3]: k+=1
        for it in e[1]:
            rows.append((u,e[0],it,e[2]==it,e[2] is not None,u in nopre,ns[it],nc[it],len(e[1]),e[3],k,e[5]==it))
        for it in e[1]: ns[it]+=1
        if e[2]: nc[e[2]]+=1
x=pd.DataFrame(rows,columns='u ts item won clicked nopre pshow pclk size r1 k ours'.split())
x.to_pickle('entries.pkl')
print('entries',len(x))
# 1) ctr and win-share by prior shows / prior clicks (same user-item)
x['ps']=np.minimum(x.pshow,6); x['pc']=np.minimum(x.pclk,4)
for nm,m in [('pre-round',x.r1==0),('R1 warm',(x.r1==1)&~x.nopre),('R1 nopre',(x.r1==1)&x.nopre)]:
    t=x[m].groupby(['pc','ps']).agg(n=('won','size'),ctr=('won','mean'))
    t['wr']=x[m&x.clicked].groupby(['pc','ps']).won.mean()
    print(nm); print(t[t.n>=150].round(3).T.to_string())
# 2) pre-round item quality: ctr on first exposures
p=x[(x.r1==0)]
g=p.groupby('item').agg(app=('won','size'),wins=('won','sum'),app_c=('clicked','sum'),users=('u','nunique'))
print('pre-round items',len(g),'apps describe',g.app.describe().round(1).to_dict(),'slate sizes',p.groupby(['u','ts']).size().value_counts().to_dict())
m=g.wins.sum()/g.app.sum(); g['q']=(g.wins+20*m)/(g.app+20); g['rank']=g.q.rank(ascending=False)
g['vt1']=(c1.valid_to.reindex(g.index)-R0)/86400; g['vt2']=(c2.valid_to.reindex(g.index)-R1)/86400
print('mean ctr',m); print(g.sort_values('q',ascending=False).head(15).assign(short=lambda d:[i[4:10] for i in d.index]).round(3).to_string(index=False))
n=x[(x.r1==1)&x.nopre]; gn=n.groupby('item').agg(app=('won','size'),app_c=('clicked','sum'),wins=('won','sum'),kmean=('k','mean')); gn['wr']=gn.wins/gn.app_c
j=gn.join(g[['app','wins','q','rank']],rsuffix='_pre').sort_values('app',ascending=False)
print('nopre R1 slate items with pre-round stats'); print(j.assign(short=[i[4:10] for i in j.index]).round(3).to_string(index=False))
jj=j[j.app_c>=25]; print('corr(pre q, R1 nopre wr) items app_c>=25:',np.corrcoef(jj.q.fillna(m),jj.wr)[0,1],len(jj))
g.to_pickle('preq.pkl')
