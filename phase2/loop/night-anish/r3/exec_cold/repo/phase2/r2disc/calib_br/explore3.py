import pandas as pd, numpy as np, collections
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
ev=pd.read_pickle(S+'r2policy/ev.pkl')
cat=pd.read_csv('C:/Users/luka/Documents/Huawei/phase-2-round-1-input/catalog.csv'); print(list(cat.columns), len(cat))
idx={it:i for i,it in enumerate(cat.itemID)}
pair=collections.Counter(); catord=0;np_=0; upair_incons=0; upair=0
for u,E in ev.items():
    up={}
    for e in E:
        if not e[3]: continue
        sl=e[1]
        for i in range(len(sl)):
            for j in range(i+1,len(sl)):
                a,b=sl[i],sl[j]
                pair[(a,b)]+=1; np_+=1; catord+= idx.get(a,-1)<idx.get(b,-1)
                if (b,a) in up: upair_incons+=1
                up[(a,b)]=1; upair+=1
inc=sum(min(v,pair.get((b,a),0)) for (a,b),v in pair.items() if a<b)
tot=sum(v for v in pair.values())
print('global pair inconsistency share', inc/tot, 'catalog-order share', catord/np_, 'within-user inconsistent', upair_incons/upair)
print(open('C:/Users/luka/Documents/Huawei/phase-2-round-1-labels.csv').readline()[:300])
