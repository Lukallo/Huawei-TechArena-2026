import os, sys; E=os.getcwd(); os.chdir("C:/ta/night-luka/phase2/loop/night-luka/R"); sys.path.insert(0,".")
src=open("p5.py").read().split('print("r3 corrected level')[0]; exec(src)
def gw(w,m=.1,d=.1,f=None):
    cg=c.c_game if f is None else f(c.c_game); num=c.c_log+w*cg-m*c.M; return np.where(num>0,num/(1+d*c.since),num)
hyb=mix(pick(md(.2,.1)),E); new=np.where(hr<24,mix(pick(gw(.5,m=.15)),ALL),hyb)
lg=lambda p: np.log(p/(1-p)); Qs={k:1/(1+np.exp(-(lg(np.clip(v,1e-4,1-1e-4))+.29))) for k,v in Q.items()}
def val2(arr,QQ):
    real=((arr==ci)&ck).astype(float); cor=real.copy()
    for i in np.where(ck)[0]:
        key=(rid[i],arr[i])
        if key in ON and not ON[key]: cor[i]=QQ[key]
    return real,cor
day=(hr//24).astype(int)
for nm,QQ in (("primary q",Q),("q +0.29 logit",Qs)):
    ra,ca=val2(new,QQ); rb,cb=val2(hyb,QQ)
    for lab_,a,b in ((("realised",ra,rb),) if nm=="primary q" else ())+((nm,ca,cb),):
        d=a-b; gs=pd.Series(d).groupby(u).sum().values; se=np.sqrt(len(gs))*gs.std()/N*100
        def sub(m):
            dm=d[ck&m]; gg=pd.Series(dm).groupby(u[ck&m]).sum().values; return dm.mean()*100, np.sqrt(len(gg))*gg.std()/(ck&m).sum()*100
        h0_,h1_=sub(half==0),sub(half==1); e_,l_=sub(day<=1),sub(day>=2); z_=sub(day==0)
        print(f"{lab_:16s} diff {d[ck].mean()*100:+.2f} (SE {se:.2f}, z {d[ck].mean()*100/se:+.1f}) | halves {h0_[0]:+.2f} ({h0_[1]:.2f}) / {h1_[0]:+.2f} ({h1_[1]:.2f}) | days0-1 {e_[0]:+.2f} ({e_[1]:.2f}) days2-4 {l_[0]:+.2f} | day0 rows only {z_[0]:+.2f} ({z_[1]:.2f})",flush=True)
chg=(new!=hyb)&ck; print("changed clicked rows",chg.sum(),"on-slate share %.3f"%np.mean([ON.get((rid[i],new[i]),True) for i in np.where(chg)[0]]),
      "; hyb picks off-slate on changed rows %.3f"%np.mean([not ON.get((rid[i],hyb[i]),True) for i in np.where(chg)[0]]))
off=[i for i in np.where(chg)[0] if not ON.get((rid[i],new[i]),True)]; print("CAND off-slate changed rows",len(off),"mean q %.3f"%np.mean([Q[(rid[i],new[i])] for i in off]),"sum q (pts of all clicked) %.2f"%(100*sum(Q[(rid[i],new[i])] for i in off)/N))
