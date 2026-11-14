import sys, pandas as pd, numpy as np
B='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
sys.path.insert(0,B+'r2disc/bestresp')
from score import decide, shipped
pd.set_option('display.width',250)
j=pd.read_pickle(B+'labels_r1/joined.pkl').drop_duplicates('rowid').set_index('rowid')
for T in sys.argv[1:]:
    te=pd.read_pickle(B+f'r2disc/bestresp/te_T{T}.pkl'); meta=pd.read_pickle(B+f'r2disc/bestresp/meta_T{T}.pkl')
    d=decide(te,meta['e_new'],ret_all=True)
    sh=shipped(d); m4=decide(te,meta['e_new'],cand='all',delta=0.1)
    x=m4.join(sh[['item','p','on_slate','y','nclk']],rsuffix='_s')
    x['ours']=x.index.map(j.ours_sf); x['sw']=x.item!=x.item_s
    x['cls']=np.where(x.f_pool>0.5,'rival',np.where(x.f_pool>0,'mid','added'))
    print('T',T,'rows',len(x),'switched %.3f'%x.sw.mean())
    s=x[x.sw]
    print(s.groupby('cls').agg(n=('y','size'),onsl=('on_slate','mean'),p=('p','mean'),p_s=('p_s','mean'),nclk=('nclk','mean')).round(3))
    a=s[(s.item==s.ours)]
    print('switched picks == ours (exact added):',len(a),'p %.3f won %.3f  c=%.2f | shipped: on slate %.3f p_s %.3f, shipped won (LB) %.3f'%(a.p.mean(),a.y.mean(),a.y.sum()/a.p.sum(),a.on_slate_s.mean(),a.p_s.mean(),a.y_s.mean()))
    a=a.assign(seg=np.where(a.nclk==0,'never clk',np.where(a.nclk_s==1,'top=1',np.where(a.nclk_s<=3,'top 2-3','top 4+'))))
    print(a.groupby('seg').agg(n=('y','size'),p=('p','mean'),won=('y','mean'),p_s=('p_s','mean'),ship_won=('y_s','mean'),ship_on=('on_slate_s','mean'),users=('user','nunique')).round(3))
    k=x[~x.sw & (x.item==x.ours)]
    print('kept shipped == ours: n',len(k),'p %.3f won %.3f'%(k.p.mean(),k.y.mean()))
    # all candidates == ours on slate (any, not just picks) by segment
    d['ours']=d.rowid.map(j.ours_sf); o=d[(d.item==d.ours)&(d.on_slate==1)]
    nmax=d.groupby('rowid').nclk.transform('max'); o=o.assign(nmax=nmax[o.index])
    o=o.assign(seg=np.where(o.nclk==0,np.where(o.never==1,'0 never shown','0 shown'),np.where(o.is_top==1,np.where(o.nclk==1,'top n=1','top n>=2'),np.where(o.nclk==1,'nontop n=1','nontop n>=2'))))
    print(o.groupby('seg').agg(n=('y','size'),p=('p','mean'),won=('y','mean'),f=('f_pool','mean')).assign(c=lambda z:z.won/z.p).round(3))
