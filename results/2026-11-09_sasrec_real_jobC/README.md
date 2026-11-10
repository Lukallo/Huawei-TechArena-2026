# Job C: SASRec + A+B blend on 3 real worlds (muthur, 9 Nov 15:54-16:33 UTC)

Code marsellus/sasrec-v2 69d4fa22 (PREREG_real.md committed first), venv312-torch (torch 2.15.0+cpu). Worlds public_conv/<w>_A from adapters 3dab7b27 (BEFORE the 41b9ef93 leak fix): R1 and the R2 AUC gate carry the catalogue/label caveats; the R2 chosen gate reads the leaky truth.npz. Verdict: blend passes 1/3 worlds (yambda, on the leaky chosen gate) -> NOT recommended. Per-world SASRec tables in <w>_sasrec.txt, gate lines in <w>_blend.txt, ledger_real.jsonl.
