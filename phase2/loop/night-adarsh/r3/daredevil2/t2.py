from lib import *
c["hit"]=(base==c.ci)
ev["pre_b"]=pd.cut(ev.pre_n.fillna(0),[-1,0,5,15,25,100]).astype(str); ev["r1_b"]=ev.r1_n.fillna(0).astype(int)
c["pre_b"]=pd.cut(c.pre_n.fillna(0),[-1,0,5,15,25,100]).astype(str); c["r1_b"]=c.r1_n.fillna(0).astype(int)
a = ev.groupby(["seg","pre_b","r1_b"]).agg(rows=("clicked","size"), users=("user_id","nunique"), click=("clicked","mean"), n=("n","mean"))
b = c.groupby(["seg","pre_b","r1_b"]).agg(hit=("hit","mean"), pc=("typ", lambda s:(s=="pastclick").mean()), nev=("typ", lambda s:(s=="neverseen").mean()))
t=a.join(b); print(t[t.rows>300].round(3).to_string())
print(ev.pre_n.fillna(0).describe())
