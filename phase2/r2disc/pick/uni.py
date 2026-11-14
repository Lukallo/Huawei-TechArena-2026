from lib import *
import sys
Td=float(sys.argv[1]); d=load(Td)
o=d[d.on_slate].copy(); print('T',Td,'on-slate past-click cands',len(o),'win',o.won.mean().round(3),'| P(on slate) all cands',d.on_slate.mean().round(3))
o['nc']=o.nclk.clip(upper=5)
def tab(col,bins=None,src=o):
    k=pd.cut(src[col],bins) if bins is not None else src[col]
    print(f'-- win rate by nclk x {col}'); print(src.groupby([k,'nc']).won.mean().unstack().round(2).to_string()); print(' n:',src.groupby(k).size().to_dict())
tab('r1rate',[-1,0,0.1,0.25,0.5,0.75,1]); tab('rival_r1',[-1,0,0.1,0.25,0.5,0.75,1])
tab('g_wr',[0,0.15,0.25,0.35,0.5,1]); tab('g_pop',[-1,2,4,5,6,7,12])
tab('nclk_r1',[-1,0,1,2,4,99]); tab('age_clk',[0,0.5,1,2,4,8,99]); tab('rrank',[-1,0,1,2,4,99]); tab('streak',[-1,0,1,2,3,99]); tab('l5',[-1,0,1,2,3,5])
tab('todn',[-1,0,1,2,4,99]); tab('lost_to',[-1,0,1,2,4,8,99]); tab('skip_after',[-1,0,1,2,4,99]); tab('lastev_clk'); tab('avg_sz_won',[0,2,3,4,5,6,20]); tab('share',[0,.1,.2,.35,.5,.75,1]); tab('dt',[0,.5,1,1.5,2,3])
d['nc']=d.nclk.clip(upper=5)
print('-- P(on slate) by nclk x r1rate'); print(d.groupby([pd.cut(d.r1rate,[-1,0,0.1,0.25,0.5,0.75,1]),'nc']).on_slate.mean().unstack().round(2).to_string())
