import sys,time,pickle,torch
sys.path.insert(0,'.')
import solution_fast as s
print("threads",torch.get_num_threads(),file=sys.stderr)
t=time.time(); out=[]
for b in s.predict("C:/Users/luka/Documents/Huawei/phase-2-round-3-input",256): out+=b
print("total",time.time()-t,len(out),file=sys.stderr)
pickle.dump(out,open("fast_out.pkl","wb"))
