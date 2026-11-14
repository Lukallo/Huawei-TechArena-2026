"""Idea 1: empirical-Bayes shrunk item CTR as the mode-2 tie-break. PREREG key (cnt, eb, last).

eb = Beta-binomial posterior mean of the item's pooled CTR before 12 Jan; prior by method of moments over items with
>= 5 impressions (binomial noise removed). Shrinkage is the textbook cure for the winner's curse in noisy CTRs.
"""
NAME = "EB-CTR tie-break"


def prepare(ctx):
    imp, clk = ctx.item_stats(ctx.CUT)
    a, b = ctx.beta_mom(imp, clk, 5)
    ctx.eb = {k: (clk[k] + a) / (imp[k] + a + b) for k in imp}
    ctx.eb_prior = a / (a + b)
    print(f"[ebctr] Beta prior a {a:.3f} b {b:.3f} (mean {a / (a + b):.4f}, strength a+b {a + b:.1f}) "
          f"over {sum(1 for k in imp if imp[k] >= 5):,} items")


def key(it, f, ctx):
    return (f["cnt"], ctx.eb.get(it, ctx.eb_prior), f["last"])
