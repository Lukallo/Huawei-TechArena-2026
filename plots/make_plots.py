#!/usr/bin/env python3
"""Leaderboard plots: where we stand, how we got here, and how much room is left
under the ~0.95 AUC ceiling (perfect within-slate ranking, see diag.py).

Update BOARD (latest public leaderboard) and HISTORY (our submissions), then run
`python3 plots/make_plots.py`."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
US = "Learn2RecSmartly"
CEIL = 0.95  # diag.py oracle: AUC if within-event ranking were perfect
RANDOM = 0.5

# public leaderboard snapshot, 25 Oct 2026 (issue #9): paste the board as "rank team score" lines
BOARD_DATE = "25 Oct 2026"
BOARD_TEXT = """
1 free lunch 0.832734
2 CSDT 0.832692
3 Slopify67 0.831985
4 YLZ 0.831531
5 The Dark Triad 0.829603
6 prjkt-avengers 0.829297
7 Nova 0.828418
8 Epsilon 0.828306
9 THUNDERSTORM 0.827804
10 Team Signal 0.827249
11 MUnemployed 0.827099
12 Triple T 0.826699
13 HalluciNation 0.826641
14 The Clanker Program 0.826628
15 PROMETEUS 0.826318
16 Vitality 0.826164
17 SignalRank – Lean Sequential Recommender 0.825627
18 HackBots 0.825614
19 What?! 0.825573
20 Learn2RecSmartly 0.825154
21 Conversion 0.825094
22 Rererererecommendation 0.824848
23 BotProof Rec 0.824413
24 SSS 0.824379
25 MYS 0.824270
26 404 Found 0.822726
27 the recommenders 0.822709
28 NextClick AI 0.822162
29 Latent Space 0.820760
30 VNAI 0.820163
31 M-IRE 0.820067
32 Beyond Baseline 0.819770
33 ChaiScript 0.819451
34 Algorithmic Frontier: Generative Sequential Recommendation 0.816794
35 Cybots 0.816673
36 Yeepee 0.814419
37 Orbit 0.813446
38 Elevated 0.812406
39 SAFA 0.812100
40 UnevenGradient 0.811629
41 Ctrl + Predict 0.811385
42 P3 Labs 0.810659
43 LocalPulse 0.805248
44 UOG 0.795329
45 Six Six Six 0.788186
46 Huawei TUDers 0.784760
47 EVA-1 0.752318
48 DCU_IT 0.619958
"""
BOARD = [(ln.split(" ", 1)[1].rsplit(" ", 1)[0], float(ln.rsplit(" ", 1)[1]))
         for ln in BOARD_TEXT.strip().splitlines()]
ADVANCE = 10  # the top 10 of the public board advance (RESEARCH_LOG section 10)
# public AUC by version (README); v1-v3 and v6-v9 are ranges, plotted at both ends; v11-v13, v17-v21 not recorded
HISTORY = [("v1", 0.7436), ("v3", 0.7980), ("v4", 0.8140), ("v5", 0.8161), ("v6", 0.8168),
           ("v9", 0.8172), ("v10", 0.8205), ("v14", 0.823090), ("v15", 0.822868), ("v16", 0.823582),
           ("v22", 0.824058), ("v26", 0.824433), ("v34", 0.824612), ("v39", 0.825087), ("v68", 0.825154)]
# public gain of each main idea (README leaderboard history)
STEPS = [("v3→v4\nfine-tuned taste", 0.8140 - 0.7980), ("v9→v10\nsphere-8", 0.8205 - 0.8172),
         ("v10→v14\nBayesian vMF", 0.823090 - 0.8205), ("v4→v5\nRocchio skips", 0.8161 - 0.8140),
         ("v5→v9\nbagging/blends", 0.8172 - 0.8161), ("v14→v16\np-weighted skips", 0.823582 - 0.823090),
         ("v16→v22\nno-click, joint", 0.824058 - 0.823582), ("v22→v68\nblend portfolio", 0.825154 - 0.824058)]

BOARD.sort(key=lambda t: -t[1])
names = [n for n, _ in BOARD]
scores = [s for _, s in BOARD]
ours = dict(BOARD)[US]
rank = names.index(US) + 1
rival, rival_score = next((n, s) for n, s in BOARD if n != US)  # best other team
top = scores[0]
cut = scores[ADVANCE - 1]  # score of the last advancing team
colors = ["#e4572e" if n == US else ("#6c8ebf" if i < ADVANCE else "#9aa5b1") for i, n in enumerate(names)]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


# 1) rudimentary: the leaderboard as bars (blue = advancing top 10)
fig, ax = plt.subplots(figsize=(9, 0.2 * len(names) + 1.2))
ax.barh(names[::-1], scores[::-1], color=colors[::-1])
ax.axvline(cut, color="#6c8ebf", ls=":", lw=1)
ax.set_xlim(0.6, 0.86)
ax.set_xlabel("public ROC AUC")
ax.tick_params(axis="y", labelsize=7)
ax.set_title(f"Leaderboard, {BOARD_DATE}: we are #{rank} of {len(names)}; top {ADVANCE} advance from {cut:.4f}")
for i, s in enumerate(scores[::-1]):
    ax.text(s + 0.001, i, f"{s:.4f}", va="center", fontsize=6)
save(fig, "1_leaderboard.png")

# 2) the full scale: random -> field -> us -> theoretical ceiling
fig, ax = plt.subplots(figsize=(10, 3.2))
ax.axvspan(top, CEIL, color="#5fad56", alpha=0.15)
ax.scatter(scores, [0] * len(scores), color=colors, s=40, zorder=3)
for x, label, c in [(RANDOM, "random\n0.50", "k"), (ours, f"us\n{ours:.4f}", "#e4572e"),
                    (CEIL, f"ceiling\n~{CEIL:.2f}", "#2b7a3d")]:
    ax.axvline(x, color=c, ls="--", lw=1)
    ax.text(x, 0.6, label, ha="center", color=c, fontsize=9)
ax.text((top + CEIL) / 2, -0.55, f"unclaimed: {CEIL - top:.3f} AUC — nobody is here yet",
        ha="center", color="#2b7a3d", fontsize=10)
ax.set_ylim(-1, 1)
ax.set_yticks([])
ax.set_xlim(0.48, 1.0)
ax.set_xlabel("ROC AUC")
ax.set_title(f"The field spans {scores[-1]:.2f}–{top:.4f} ({BOARD_DATE}); the ceiling is ~{CEIL}")
save(fig, "2_ceiling_scale.png")

# 3) share of the achievable lift (random -> ceiling) each team has captured
share = [(s - RANDOM) / (CEIL - RANDOM) for s in scores]
ours_share, rival_share = (ours - RANDOM) / (CEIL - RANDOM), (rival_score - RANDOM) / (CEIL - RANDOM)
fig, ax = plt.subplots(figsize=(9, 0.2 * len(names) + 1.2))
ax.barh(names[::-1], [1] * len(names), color="#eef0f2")
ax.barh(names[::-1], share[::-1], color=colors[::-1])
for i, f in enumerate(share[::-1]):
    ax.text(f + 0.01, i, f"{f:.1%}", va="center", fontsize=6)
ax.tick_params(axis="y", labelsize=7)
ax.set_xlim(0, 1)
ax.set_xlabel(f"share of achievable lift captured  (AUC − 0.5) / ({CEIL} − 0.5)")
diff = (ours_share - rival_share) * 100
ax.set_title(f"We hold {ours_share:.1%} of the possible lift; "
             + (f"{diff:.2f} points ahead of {rival}" if diff >= 0 else f"{rival} is {-diff:.2f} points ahead"))
save(fig, "3_share_of_ceiling.png")

# 4) our trajectory vs the best other team and the ceiling
fig, ax = plt.subplots(figsize=(10, 5))
xs = range(len(HISTORY))
ax.plot(xs, [s for _, s in HISTORY], "o-", color="#e4572e", label=US)
ax.axhline(rival_score, color="#333", ls="--", lw=1, label=f"best other team: {rival} {rival_score:.4f}")
ax.axhline(cut, color="#6c8ebf", ls=":", lw=1, label=f"top-{ADVANCE} cutoff {cut:.4f}")
ax.axhline(CEIL, color="#2b7a3d", ls="--", lw=1, label=f"ceiling ~{CEIL}")
ax.fill_between([-0.5, len(HISTORY) - 0.5], top, CEIL, color="#5fad56", alpha=0.1)
for x, (v, s) in zip(xs, HISTORY):
    ax.annotate(f"{s:.4f}", (x, s), textcoords="offset points", xytext=(0, -14),
                ha="center", fontsize=8)
ax.set_xticks(list(xs), [v for v, _ in HISTORY])
ax.set_xlim(-0.5, len(HISTORY) - 0.5)
ax.set_ylim(0.73, 0.96)
ax.set_ylabel("public ROC AUC")
ax.set_title("Our public submissions (v17–v21 not recorded; v26–v68 are rank blends)")
ax.legend(loc="upper left")
save(fig, "4_trajectory.png")

# 5) the gaps to the top 10 and to #1, measured in our own past improvements
gap10, gap1 = cut - ours, rival_score - ours
fig, ax = plt.subplots(figsize=(11, 4.8))
labels = [l for l, _ in STEPS] + [f"gap to\ntop {ADVANCE}", "gap to #1"]
vals = [d for _, d in STEPS] + [gap10, gap1]
bars = ax.bar(labels, vals, color=["#9aa5b1"] * len(STEPS) + ["#6c8ebf", "#e4572e"])
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.0003, f"{v:+.4f}", ha="center", fontsize=9)
ax.axhline(gap10, color="#6c8ebf", ls=":", lw=1)
ax.tick_params(axis="x", labelsize=8)
ax.set_ylabel("public AUC")
n_big = sum(d >= gap10 for _, d in STEPS)
ax.set_title(f"Reaching the top {ADVANCE} needs {gap10:+.4f}: {n_big} of our {len(STEPS)} past steps were that big")
save(fig, "5_margin_vs_past_gains.png")

print(f"we are #{rank} of {len(names)}; top-{ADVANCE} cutoff {cut:.6f}; best other team {rival} {rival_score:.6f}; "
      f"wrote plots to", OUT)
