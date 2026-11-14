"""Idea 2: dynamic (time-discounted) shrunk item CTR as the mode-2 tie-break. PREREG key (cnt, dyn, last).

dyn = Beta-binomial posterior mean with every pooled impression and click discounted by 0.8 per day before 12 Jan:
the fixed-rate form of a Gamma-Poisson drifting CTR (Agarwal, Chen & Elango, WWW 2009). Prior by method of moments on
the discounted counts (items with >= 2 discounted impressions).
"""
NAME = "dynamic-CTR tie-break"


def prepare(ctx):
    imp, clk = ctx.item_stats(ctx.CUT, discount=0.8)
    a, b = ctx.beta_mom(imp, clk, 2)
    ctx.dyn = {k: (clk[k] + a) / (imp[k] + a + b) for k in imp}
    ctx.dyn_prior = a / (a + b)
    print(f"[dynctr] discount 0.8/day; Beta prior a {a:.3f} b {b:.3f} (mean {a / (a + b):.4f}, strength {a + b:.1f})")


def key(it, f, ctx):
    return (f["cnt"], ctx.dyn.get(it, ctx.dyn_prior), f["last"])
