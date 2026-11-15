exec(open('eval.py').read().split('base, _ = sc')[0])
res={k:sc(k)[0] for k in ['p_e36','p_e36_alt','p_m0.15','p_ratio_a0b6','p_r3_alt']}
for a,b in [('p_ratio_a0b6','p_e36'),('p_m0.15','p_e36'),('p_ratio_a0b6','p_e36_alt'),('p_e36','p_r3_alt')]:
    for v in VAR:
        do=res[a][v][1]-res[b][v][1]; dr=np.where(ck,res[a][v][0]-res[b][v][0],0)
        print(a,'vs',b,v,'off %+.3f (%.3f) h %+.3f/%+.3f | real %+.3f (%.3f)'%(do.sum()/n*100,se(do,n),do[h==0].sum()/(h==0).sum()*100,do[h==1].sum()/(h==1).sum()*100,dr.sum()/ck.sum()*100,se(dr,ck.sum())))
