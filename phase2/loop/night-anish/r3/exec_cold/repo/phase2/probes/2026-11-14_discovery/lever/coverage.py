"""Fact check: are the top decayed-CTR items (fit on all round-1 feedback, as at the venue) among the solution's
popularity candidates (top-k_pop=10 by last-7-day clicks) or lane A's pop_order fill?"""
import numpy as np
from common import *
f,c,items,_=load(0.8); n=len(items)
FE=f.timestamp.max()+1
w=np.exp(-(FE-f.timestamp.values)/(48*3600))
imp=np.bincount(f.i,weights=w,minlength=n); clk=np.bincount(f.i,weights=w*f.clicked.values,minlength=n); g=clk.sum()/imp.sum()
d=(clk+20*g)/(imp+20); pop=np.bincount(f.i,weights=f.clicked,minlength=n)
oc=np.argsort(-pop,kind='stable'); od=np.argsort(-d)
incat=np.isin(items,c.itemID.values)
od=od[incat[od]]; oc=oc[incat[oc]]
for K in (1,5,10):
    for P in (10,50,200):
        print(f"top-{K} dctr48 items within top-{P} by clicks: {np.isin(od[:K],oc[:P]).mean():.2f}")
print("rank by clicks of the top-5 dctr items:", [int(np.flatnonzero(oc==x)[0]) for x in od[:5]])
print("clicks/imps of top-5 dctr:", [(int(pop[x]), int(np.bincount(f.i,minlength=n)[x])) for x in od[:5]])
