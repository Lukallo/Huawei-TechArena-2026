s = open('tools/loop/mg_c8_pretest.py', encoding='utf-8').read(); blk = open('work_c5/r15_block.txt', encoding='utf-8').read()
a = 'zb = norm.ppf((pd.Series(base).rank().values - 0.5) / n)'
assert s.count(a) == 1; s = s.replace(a, blk + a)
b = '"AD": AD,'
assert b in s; s = s.replace(b, '"R15": R15, "R15L": ["r15_lr"], ' + b)
open('tools/loop/mg_r15_pretest.py', 'w', encoding='utf-8').write(s); print('ok')
