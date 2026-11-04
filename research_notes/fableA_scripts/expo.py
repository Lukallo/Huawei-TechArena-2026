import sys; sys.path.insert(0,"work"); from common import *
C4=C0+4*86400; V=item_vectors(C4)
evs=np.where((e_ts>=C4)&(hl>=5))[0]; rng=np.random.default_rng(0); rng.shuffle(evs); evs=evs[:80000]
rows=rows_of(evs); ri=r_item[rows]; U=user_vectors(evs,V); Vs=V[ri].reshape(-1,10,V.shape[1])
cos=np.einsum('ek,eik->ei',U,Vs); rep=repeat_flag(rows).reshape(-1,10).astype(bool)
rnd=rng.integers(0,NI,(len(evs),10)); cos_r=np.einsum('ek,eik->ei',U,V[rnd])
print("mean cos(u, shown item):",cos.mean().round(4),"| shown non-repeat:",cos[~rep].mean().round(4),"| shown repeat:",cos[rep].mean().round(4),"| random item:",cos_r.mean().round(4), "| sd cos random:",cos_r.std().round(3))
# exposure-popularity weighted random (match the sampler's static propensity)
pre=rts<C4; iim=np.bincount(r_item[pre],minlength=NI).astype(float); prob=iim/iim.sum()
rndp=rng.choice(NI,(len(evs),10),p=prob); print("random item, impression-weighted:",np.einsum('ek,eik->ei',U,V[rndp]).mean().round(4))
# by evidence: does the taste bias of exposure grow with history length?
for a,b in [(5,10),(11,19),(20,20)]:
    m=(hl[evs]>=a)&(hl[evs]<=b); print(f"  h_len {a}-{b}: mean cos shown non-repeat {cos[m][~rep[m]].mean():.4f}")
# persistence: cos(shown item, user's LAST clicked item) vs cos(shown, a random history item)
last=np.array([h_item[h_off[e+1]-1] for e in evs]); first=np.array([h_item[h_off[e]] for e in evs])
cl=np.einsum('ek,eik->ei',V[last],Vs); cf=np.einsum('ek,eik->ei',V[first],Vs)
print("mean cos(shown non-repeat, last clicked):",cl[~rep].mean().round(4),"vs oldest history click:",cf[~rep].mean().round(4))
# is the slate's taste bias stronger right after a click (short gap since last click)?
gap=(e_ts[evs]-np.array([h_ts[h_off[e+1]-1] for e in evs]))/3600
for a,b in [(0,1),(1,6),(6,24),(24,1e9)]:
    m=(gap>=a)&(gap<b); print(f"  gap since last click {a}-{b}h ({m.mean():.2f}): mean cos shown non-repeat {cos[m][~rep[m]].mean():.4f}, cos to last click {cl[m][~rep[m]].mean():.4f}, repeat share {rep[m].mean():.4f}")
# slate internal similarity vs random slates
G=np.einsum('eik,ejk->eij',Vs,Vs); off=(G.sum((1,2))-10)/90; Gr=np.einsum('eik,ejk->eij',V[rnd],V[rnd]); print("mean within-slate item-item cos: real",off.mean().round(4),"random",((Gr.sum((1,2))-10)/90).mean().round(4))
