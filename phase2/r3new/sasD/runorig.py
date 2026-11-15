import sys,time,pickle
sys.path.insert(0,'.')
import solution_orig as s
t=time.time(); out=[]
for b in s.predict("C:/Users/luka/Documents/Huawei/phase-2-round-3-input",256): out+=b
print("total",time.time()-t,len(out),file=sys.stderr)
pickle.dump(out,open("orig_out.pkl","wb"))
