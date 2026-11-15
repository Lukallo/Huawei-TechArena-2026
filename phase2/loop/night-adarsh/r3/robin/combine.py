# final pick = solution re-offer/r3-rules key (ro_key) where set, else our submitted r2ad offer (lane A proxy:
# the lane A model is not on this laptop). Optional alt_hits applied to lane-A rows the way solution.score_rows does.
import sys, json, pandas as pd
H = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin/'
x = pd.read_csv(H + 'd_r2/x_pred.csv'); ad = pd.read_csv('C:/ta/data/r2ours/r2_ours_submitted_model_r2ad.csv').set_index('rowid').itemID
for name in sys.argv[1:]:
    ro = json.load(open(H + f'out/ro_{name}.json'))
    p = pd.Series([k if k is not None else ad[r] for k, r in zip(ro, x.rowid)], index=x.rowid, name='itemID')
    p.to_frame().to_csv(H + f'out/c_{name}.csv'); print(name, 'lane-A proxy rows', sum(k is None for k in ro))
