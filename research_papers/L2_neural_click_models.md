# Neural Click Models for Recommender Systems
- **Authors / venue / year:** Mikhail Shirokikh, Ilya Shenbin, Anton Alekseev, Anna Volodkevich, Alexey Vasilev, Andrey V. Savchenko, Sergey Nikolenko (Sber AI Lab / PDMI RAS) / SIGIR 2024, arXiv 2409.20055 / 2024
- **URL:** https://arxiv.org/abs/2409.20055
- **Topic lane:** 2 slate/exposure
- **Licence / PDF stored:** link only

## 3-line takeaway
1. Treats a recommendation slate like a SERP: click on item k depends on user history *and* on the other items in the slate; NCM = GRU over the slate with a "readout" of the previous click decision; variants AdvNCM (adversarial), RANCM (random-access, can stop early), SCOT (session-wise clicked-only Transformer).
2. Evaluated on ContentWise Impressions and RL4RS-Slate (NetEase mobile game slates, high positive rate): slate-wise Transformer is the strongest baseline; readout of previous clicks is the most important ingredient; learnable embeddings barely beat SVD embeddings; cold users are initialised as the **mean embedding of previously clicked items**.
3. Classical cascade/DBN/UBM are only related work; these learned slate models are what you fit when position is unknown but slate context matters.

## Relevance to our problem
Confirms that on slate datasets a slate-wise Transformer (which we already have as the MNL slate transformer) is the right architecture class and that the easy wins are (i) SVD/ALS item embeddings as input instead of learned-from-scratch (we have ALS/MF vectors — feed them as frozen inputs to the slate transformer to help thin items), and (ii) cold-user initialisation = mean of clicked-item embeddings (we should make sure the transformer's user token for 0–2-history users is the mean item embedding rather than a learned UNK token). RL4RS-Slate is the closest *public* dataset to ours if we want an external sanity check of the pipeline.

## Testable in ≤3 h on our features?
**yes.** How: in the existing MNL slate transformer, (1) replace / concatenate the learned item embedding with frozen ALS + MAP-taste vectors (R^8 each) via a linear projection; (2) for users with <3 history clicks, set the history representation to the mean of the clicked-item embeddings (or the group centroid when 0), instead of padding; retrain one seed, add to the Caruana blend.

## Expected effect on global AUC and risk
+0.0001 to +0.0003, mostly via the cold-user segment of the transformer member; risk: low-medium (one retrain of the transformer, ~1 h), blend will down-weight it if it does not help.
