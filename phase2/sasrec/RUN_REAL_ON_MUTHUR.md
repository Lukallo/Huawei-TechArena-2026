# muthur job: SASRec + A+B blend on the three REAL converted worlds

Pre-registration: `phase2/sasrec/PREREG_real.md` (committed in 69d4fa22, **before** this job runs; do not edit it after
the run starts). Code commit to run: **69d4fa22** (branch `marsellus/sasrec-v2`; later commits only add this file).
Data: `public_conv/{movielens,kuairand,yambda}` made by `phase2/data/adapters.py` @ 3dab7b27. Offline design study:
nothing fitted here ships or leaves muthur. **16 cores.** Don't start inside the 10 Nov rehearsal block (18:00-23:00
UTC) unless these 16 cores are free of it.

## 0. Torch venv (once, ~2 min)
`--system-site-packages` exposes the *system* Python's packages, not venv312's, so the `.pth` line below adds
venv312's site-packages (same numpy / polars 2.1 / lightgbm 4.7 / scipy / pandas, no reinstall).
```bash
cd ~/work/nesto/huawei
python3.12 -m venv --system-site-packages venv312-torch
venv312-torch/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
echo "$PWD/venv312/lib/python3.12/site-packages" > venv312-torch/lib/python3.12/site-packages/zz_venv312.pth
PY=$PWD/venv312-torch/bin/python
$PY -c "import torch, numpy, polars, lightgbm, scipy; print(torch.__version__, numpy.__version__, polars.__version__, lightgbm.__version__)"
#   expect torch 2.x+cpu, polars 2.1.x, lightgbm 4.7.x
```

## 1. Checkout (separate worktree; the rehearsal checkout `tk` is untouched)
```bash
cd ~/work/nesto/huawei
git -C tk fetch origin marsellus/sasrec-v2
git -C tk worktree add ../tks 69d4fa22
git -C tks log -1 --format=%h                       # must print 69d4fa22
md5sum tks/phase2/sasrec/{sasrec.py,blend_ab.py,test_sasrec.py,PREREG_real.md}
$PY tks/phase2/sasrec/test_sasrec.py --smoke --threads 4 | tail -1          # must print "SMOKE OK (..s)"  (~20 s)
O=$PWD/real_sasrec; C=$PWD/public_conv; mkdir -p $O
for w in movielens kuairand yambda; do echo "$w $(cat $C/$w/meta.json | head -c 400)"; ls $C/$w; done > $O/worlds.txt
md5sum $C/{movielens,kuairand,yambda}/{train.csv,evaluation.csv,eval_labels.csv,truth.npz} > $O/MD5SUMS_inputs
```
Check `worlds.txt` first: each world needs train.csv, evaluation.csv, eval_labels.csv; truth.npz enables the
primary chosen-rate rule (else the AUC rule applies, PREREG_real R2). Write down train_events / users / items.

## 2. R1: SASRec v1 alone (3 worlds in parallel, 5 threads each = 15 cores)
```bash
cd ~/work/nesto/huawei
for w in movielens kuairand yambda; do
  OMP_NUM_THREADS=5 $PY tks/phase2/sasrec/test_sasrec.py --data $C/$w --split-day 5 --end-day 7 --seeds 0,1 \
      --epochs 20 --budget 900 --threads 5 --no-exposure-ablation --boot 200 \
      --dump $O/${w}_sasrec.npz > $O/${w}_sasrec.txt 2>&1 &
done; wait
tail -n 25 $O/*_sasrec.txt
```
(No `--oracle`: truth.npz is leaky on these worlds. v1 config = the script defaults: d 32, 2 layers, maxlen 50,
bs 32, lr 2e-3, sampled loss. Typed `histories.jsonl` are not used: v1 is clicks-only.)

## 3. R2: the pre-registered A+B blend gate (3 worlds in parallel, 5 threads each)
```bash
cd ~/work/nesto/huawei
for w in movielens kuairand yambda; do
  N_THREADS=5 OMP_NUM_THREADS=5 $PY tks/phase2/sasrec/blend_ab.py --data $C/$w --bag 3 --noise within-user \
      --budget 900 --epochs 20 --ledger $O/ledger_real.jsonl --name "A+B blend real $w" \
      --out $O/${w}_blend.json > $O/${w}_blend.txt 2>&1 &
done; wait
grep -h "^dev:\|^test \|^chosen \|^no truth\|^{" $O/*_blend.txt | cut -c1-400
md5sum $O/* > $O/MD5SUMS
```
Verdict per world (PREREG_real R2): PASS iff the `chosen logit` line ends in PASS **and** the real-label AUC delta in
the `test logit` line is >= 0 (no truth.npz: the `test logit` gate alone). Overall: blend recommended iff >= 2 of 3.

## 4. Wall time (estimate, 16 cores)
Basis (measured on the 4-core box): one SASRec v1 fit = 57-92 s for 20 epochs at 3k users / ~45k clicks with
2 threads; lane A fit 5-18 s. Real worlds may have several times more clicks per user, so each SASRec fit is capped
by `--budget 900` s (report the epochs reached). R1: 2 fits per world, parallel: **~10-30 min** (cap 30 min).
R2: per world 6 SASRec fits (bag 3 x dev + test) + 6 lane A fits: **~30-90 min** (cap ~95 min). Setup ~5 min.
**Total ≈ 1-2 h, hard upper bound ≈ 2.2 h.** If a world exceeds 3k users / 20k items, expect the upper end.

## 5. What to post (results only, in the project channel; verbatim failures)
Per world, one block:
1. `worlds.txt` line (users, items, train events, click share) and whether truth.npz exists.
2. R1: from `${w}_sasrec.txt`: the HR@10 / NDCG@10 table and the slate-AUC table (sasrec/s0, s1 vs pop and
   recent+pop with CIs), epochs reached and train seconds (`== timing ==`).
3. R2: the `dev:` line (w for logit / rank, dev AUC A, B, blend), both `test` lines (AUC gate on REAL labels),
   both `chosen` lines (gate on the semi-synthetic listener), the final `{...}` line, and the verdict per the rule.
4. Overall verdict (>= 2 of 3) and `MD5SUMS`. Attach `ledger_real.jsonl`.
Then delete nothing: keep `real_sasrec/` for the reviewer. Never copy public data or models into a repo or to the venue.
