p='solution.py'; s=open(p,encoding='utf-8').read()
R=[("E = len(rows); K = len(rows[0][2])","E = len(rows); K = max(len(r[2]) for r in rows)   # [sasA] slates can be <K items"),
("ITM = np.zeros((E, K), np.int64); LAB = np.zeros((E, K), np.float32)","ITM = np.zeros((E, K), np.int64); LAB = np.zeros((E, K), np.float32); MSK = np.zeros((E, K), np.float32)"),
("ITM[e] = its; LAB[e] = cl","n_ = len(its); ITM[e, :n_] = its; LAB[e, :n_] = cl; MSK[e, :n_] = 1"),
("SEQ, LN, ITM, LAB = (torch.tensor(x) for x in (SEQ, LN, ITM, LAB))","SEQ, LN, ITM, LAB, MSK = (torch.tensor(x) for x in (SEQ, LN, ITM, LAB, MSK))"),
("pw = torch.tensor([(LAB == 0).sum() / max((LAB == 1).sum(), 1)], device=dev)","pw = torch.tensor([((LAB == 0) & (MSK > 0)).sum() / max((LAB == 1).sum(), 1)], device=dev)"),
("lossf = nn.BCEWithLogitsLoss(pos_weight=pw)","lossf = nn.BCEWithLogitsLoss(pos_weight=pw, reduction='none')"),
("lossf(model.score(model.h(SEQ[b].to(dev), LN[b].to(dev)), ITM[b].to(dev)), LAB[b].to(dev)).backward()",
 "mb = MSK[b].to(dev); ((lossf(model.score(model.h(SEQ[b].to(dev), LN[b].to(dev)), ITM[b].to(dev)), LAB[b].to(dev)) * mb).sum() / mb.sum()).backward()")]
for a,b in R:
    assert s.count(a)==1,a; s=s.replace(a,b)
open(p,'w',encoding='utf-8',newline='\n').write(s)
