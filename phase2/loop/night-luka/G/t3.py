import pandas as pd, numpy as np
B="C:/Users/luka/Documents/Huawei/"
for r in (1,2):
    cat=pd.read_csv(B+f"phase-2-round-{r}-input/catalog.csv"); t0=1736380800+(r-1)*432000
    cat["f"]=((cat.valid_from-t0)/86400).round(1); cat["d"]=((cat.valid_to-cat.valid_from)/86400).round(1); cat["e"]=((cat.valid_to-t0)/86400).round(1)
    print(r,len(cat)); print(pd.crosstab(np.floor(cat.f),np.ceil(cat.e)))
    print(cat.d.describe().round(2).to_dict())
    c=pd.read_parquet(f"cand{r}.parquet")
    c["exp_in"]=(c.valid_to-c.t)/86400
    print(c.exp_in.describe().round(2).to_dict())
    print("cands per row by day",c.groupby((c.hrs//24)).size()/c.groupby((c.hrs//24)).rowid.nunique())
