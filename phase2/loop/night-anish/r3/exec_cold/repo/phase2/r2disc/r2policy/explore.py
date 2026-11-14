import pandas as pd, numpy as np, json
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
j=pd.read_pickle(S+'labels_r1/joined.pkl')
print(j.dtypes); print(j.shape); print(j.head(2).to_string())
print(j['size'].describe()); print('click rate',j.clicked_item.notna().mean())
I='C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
cat=pd.read_csv(I+'catalog.csv'); print(cat.shape, cat.dtypes); print(cat.describe().to_string())
n=0; nc=0; sz=[]; us=set(); ts=[]
for l in open(I+'feedback.jsonl'):
    e=json.loads(l); n+=1; nc+= e['clicked_item'] is not None; sz.append(len(e['displayed_items'])); us.add(e['user_id']); ts.append(e['timestamp'])
    if n==1: print(e)
print(n,nc,np.mean(sz),len(us),min(ts),max(ts))
print(j.timestamp.min(),j.timestamp.max(), j.user_id.nunique())
print(((j.timestamp-1736380800)//86400).value_counts().sort_index())
