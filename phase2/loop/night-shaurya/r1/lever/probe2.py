"""Follow-up to H3 (H3b): split missdecay's misses into 'another favourite won' (lam) and 'no click / outside item'
(out). H3 showed dropping the latter costs -3; test whether weighting it MORE than missdecay's 0.1 helps.
SELECT split only. Usage: python probe2.py -> probe2_out.txt"""
import sys, os
sys.argv = [sys.argv[0], 'none']
import probe as p
p.fo = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'probe2_out.txt'), 'w')
for lam, out in [(0.1, 0.1), (0.05, 0.15), (0.0, 0.1), (0.05, 0.1), (0.1, 0.15), (0.1, 0.2), (0.0, 0.2)]:
    p.run(f'H3b lam={lam} out={out} d=0.1(Ls)', p.h3(lam, 0.1, out))
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'probe2_out.txt.done'), 'w').write('done\n')
