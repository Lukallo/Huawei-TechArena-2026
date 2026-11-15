from lib import *
m2=load("p_m2.csv"); ad=load("C:/ta/data/r2ours/r2_ours_submitted_model_r2ad.csv")
paired(m2, label="m2 vs 151"); paired(ad, label="ad vs 151")
w=c.seg=="warm"
for col,bins in (("h_cr",[-.01,.1,.2,.3,.4,.5,.7,1]),("r1_cr",[-.01,.07,.14,.27,.4,.6,1]),("h_n",[0,15,20,25,30,40,100])):
    b=pd.cut(c[col],bins)
    for k in b.cat.categories:
        mk=(b==k)&w
        if mk.sum()<50: continue
        d=((m2==c.ci).astype(float)-(base==c.ci))[mk]
        ww=c.w[mk]
        print(col, k, "clicked rows", mk.sum(), "users", c.user_id[mk].nunique(), "151 hit %.3f"%(base==c.ci)[mk].mean(), "m2-151 real %+.3f ipw %+.3f"%(d.mean(), (d*ww).sum()/ww.sum()), "changed %.2f"%(m2!=base)[mk].mean())
