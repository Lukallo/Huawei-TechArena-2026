s = open('tools/loop/mg_c8_pretest.py', encoding='utf-8').read(); blk = open('work_c5/r1_block.txt', encoding='utf-8').read()
a = 'zb = norm.ppf((pd.Series(base).rank().values - 0.5) / n)'
assert s.count(a) == 1; s = s.replace(a, blk + a)
b = '"AD": AD,'
assert b in s; s = s.replace(b, '"R1I": R1I, "R1E": R1E, "R1": R1I + R1E, ' + b)
open('tools/loop/mg_r1_pretest.py', 'w', encoding='utf-8').write(s); print('ok')
