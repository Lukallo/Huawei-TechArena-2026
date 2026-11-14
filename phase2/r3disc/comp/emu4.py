import pandas as pd, numpy as np
from emu3 import get, compare
pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
rules={'m2':lambda P:P.c*1e6-P.age_c,
 'most recent click':lambda P:-P.age_c,
 'mode of in-round clicks, then m2':lambda P:P.c_r*1e9+P.c*1e4-P.age_c,
 'in-round clicks x2':lambda P:(2*P.c_r+P.c_o)*1e4-P.age_c,
 'in-round clicks x0.5':lambda P:(0.5*P.c_r+P.c_o)*1e4-P.age_c,
 'ctr(1,14)':lambda P:(P.c+1)/(P.s+14),
 'ctr(2,20)':lambda P:(P.c+2)/(P.s+20),
 'ctr in-round only (1,5)':lambda P:(P.c_r+1)/(P.s_r+5)+1e-4*P.c,
 'ctr in-round only (1,10)':lambda P:(P.c_r+1)/(P.s_r+10)+1e-4*P.c,
 '(1+2c_r+c_o)/(14+2s_r+s_o)':lambda P:(1+2*P.c_r+P.c_o)/(14+2*P.s_r+P.s_o),
 '(1+c_r+c_o)/(14+s_r+0*s_o)':lambda P:(1+P.c)/(14+P.s_r),
 'c-0.1s':lambda P:P.c-0.1*P.s,
 'c-0.1lost':lambda P:P.c-0.1*P.lost,'c-0.3lost':lambda P:P.c-0.3*P.lost,
 'c-0.1noclk':lambda P:P.c-0.1*P.noclk,'c-0.2noclk':lambda P:P.c-0.2*P.noclk,'c-0.3noclk':lambda P:P.c-0.3*P.noclk,'c-0.2noclk-0.05lost':lambda P:P.c-0.2*P.noclk-0.05*P.lost,
 'ctr(1,14) on noclk only':lambda P:(P.c+1)/(P.c+P.noclk+14),
}
for dd in (0,2,3,4):
    O=compare(get(dd),rules); print(f'--- T=day {dd}'); print(O.round(2).to_string())
