import csv, json, sys
def rd(p): return dict(list(csv.reader(open(p)))[1:])
F='../../r0/franky/'
cases=[('b_flag1','out_b_flag1.csv','br_b.json','out_a_base.csv'),
       ('c_r3_nomodel','out_c_r3_nomodel.csv','br_r3nm.json','out_c_r3_nomodel_f0.csv'),
       ('c_fake_ok','out_c_fake_ok.csv','br_c_ok.json',F+'out_fake_ok.csv'),
       ('c_load_raise','out_c_load_raise.csv','br_c_load_raise.json',F+'out_load_raise.csv'),
       ('c_score_raise','out_c_score_raise.csv','br_c_score_raise.json',F+'out_score_raise.csv'),
       ('c_score_raise_late','out_c_score_raise_late.csv','br_c_score_raise_late.json',F+'out_score_raise_late.csv'),
       ('c_score_slow','out_c_score_slow.csv','br_c_score_slow.json',F+'out_score_slow.csv'),
       ('c_load_slow','out_c_load_slow.csv','br_c_load_slow.json',F+'out_load_slow.csv')]
for name,o,b,ref in cases:
    try: out=rd(o); br=json.load(open(b)); rf=rd(ref)
    except Exception as e: print(name,'MISSING',e); continue
    nb=len(br); mism=sum(1 for k,v in br.items() if out.get(k)!=v)
    ch=sum(1 for k in out if out[k]!=rf.get(k)); chb=sum(1 for k in br if out.get(k)!=rf.get(k))
    nonbr_diff=sum(1 for k in out if k not in br and out[k]!=rf.get(k))
    br_ne_ref=sum(1 for k,v in br.items() if rf.get(k)!=v)
    print(f'{name}: rows {len(out)}, br picks {nb}, out!=br {mism}, changed vs flag0 ref {ch} (on br rows {chb}, non-br rows {nonbr_diff}); ref!=br on {br_ne_ref} br rows')
