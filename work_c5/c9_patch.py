# Insert CYCLE9 H1/H2 code blocks (from docs/LOOP_magpie/CYCLE9_FABLE.md) into a copy of mg_c8_pretest.py -> mg_c9_pretest.py
import re
doc = open('docs/LOOP_magpie/CYCLE9_FABLE.md', encoding='utf-8').read().split('\n')
def block(start_line):   # python code block starting after the line index containing ```python at/after start_line
    i = next(k for k in range(start_line, len(doc)) if doc[k].strip() == '```python')
    j = next(k for k in range(i + 1, len(doc)) if doc[k].strip() == '```')
    return '\n'.join(l[2:] if l.startswith('  ') else l for l in doc[i + 1:j])
h1 = block(43); h2 = block(86)
code = 'hca = Yv.any(1)   # event has-click (Fable code calls it hc)\n' + (h1 + '\n' + h2).replace('roc_auc_score(hc,', 'roc_auc_score(hca,').replace('roc_auc_score(hc[', 'roc_auc_score(hca[')
s = open('tools/loop/mg_c8_pretest.py', encoding='utf-8').read()
a = 'zb = norm.ppf((pd.Series(base).rank().values - 0.5) / n)'
assert s.count(a) == 1; s = s.replace(a, '# ======================== CYCLE 9 (Fable H1/H2)\n' + code + '\n\n' + a)
b = '"AD": AD,'
assert b in s; s = s.replace(b, '"UC0": UC0, "UTB": UTB, "GP": GP, ' + b)
open('tools/loop/mg_c9_pretest.py', 'w', encoding='utf-8').write(s)
print('ok')
