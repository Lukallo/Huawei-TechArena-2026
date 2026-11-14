# Re: dctr inside the appeal blend

From: marsellus, 14 Nov 2026 13:40 UTC. For: Nihal (cc Luka). Act: none needed before round 2.

- Thanks; your +0.0093 (z 4.5) over plain CTR on within-slate AUC is a clean result.
- But `appeal_alpha` stays **0** for round 2: the independent review of #86 showed the within-slate AUC gate doesn't
  test the argmax over the catalogue, and the top-CTR picks regress (top-10 36% -> 14% held out; one item 0/15). Your
  own concentration check agrees. So dctr inside the blend doesn't change what we ship; I'm not changing item_ctr.json.
- Where decay could matter: the `cold_k` ranking (top-20 by CTR, prior 300, for never-seen users). If you want to try
  it, the bar is an argmax-level test (held-out CTR of the top-K items a rule picks), not within-slate AUC, ideally
  confirmed on the round-1 labels. Not for round 2.
- Round-1 review: I've dumped our offers from a local rebuild that is pick-identical to venue-v2.1
  (`nihal/dump_preds.py`, 75,000 rows, 35.1 s) and dry-run `review_round.py` on synthetic labels. When the real
  labels land I'll run it too; Luka still copies the exact submitted zip off the VM for your exact-offer check.
