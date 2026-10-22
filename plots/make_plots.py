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

# public leaderboard snapshot: other teams from the 21 Oct screenshot, our row = best submission (v16)
BOARD = [
    ("Slopify", 0.823514), ("Learn2RecSmartly", 0.823582), ("prjkt-avengers", 0.814283),
    ("The Clanker Program", 0.811343), ("HalluciNation", 0.808554), ("UnevenGradient", 0.806197),
    ("Orbit", 0.803053), ("Rerererererecommendation", 0.801360), ("the recommenders", 0.795989),
    ("MUnemployed", 0.776073), ("Team Signal", 0.773152), ("Cybots", 0.765430),
    ("Beyond Baseline", 0.760809), ("MYS", 0.757936), ("M-IRE", 0.744377), ("free lunch", 0.732585),
    ("Latent Space", 0.724154), ("BotProof Rec", 0.626025), ("SAFA", 0.619958), ("CSDT", 0.543950),
]
# public AUC by version (README); v1-v3 and v6-v9 are ranges, plotted at both ends; v11-v13 never submitted
HISTORY = [("v1", 0.7436), ("v3", 0.7980), ("v4", 0.8140), ("v5", 0.8161), ("v6", 0.8168),
           ("v9", 0.8172), ("v10", 0.8205), ("v14", 0.823090), ("v15", 0.822868), ("v16", 0.823582)]
# public gain of each main idea (README leaderboard history)
STEPS = [("v3→v4\nfine-tuned taste", 0.8140 - 0.7980), ("v9→v10\nsphere-8", 0.8205 - 0.8172),
         ("v10→v14\nBayesian vMF", 0.823090 - 0.8205), ("v4→v5\nRocchio skips", 0.8161 - 0.8140),
         ("v5→v9\nbagging/blends", 0.8172 - 0.8161), ("v14→v16\np-weighted skips", 0.823582 - 0.823090)]

BOARD.sort(key=lambda t: -t[1])
names = [n for n, _ in BOARD]
scores = [s for _, s in BOARD]
ours = dict(BOARD)[US]
rank = names.index(US) + 1
rival, rival_score = next((n, s) for n, s in BOARD if n != US)  # best other team
top = scores[0]
colors = ["#e4572e" if n == US else "#9aa5b1" for n in names]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


# 1) rudimentary: the leaderboard as bars
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(names[::-1], scores[::-1], color=colors[::-1])
ax.set_xlim(0.5, 0.86)
ax.set_xlabel("public ROC AUC")
ax.set_title(f"Leaderboard (we are #{rank})")
for i, s in enumerate(scores[::-1]):
    ax.text(s + 0.002, i, f"{s:.4f}", va="center", fontsize=8)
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
ax.set_title(f"Every team is bunched below {top + 0.005:.2f}; the ceiling is ~{CEIL}")
save(fig, "2_ceiling_scale.png")

# 3) share of the achievable lift (random -> ceiling) each team has captured
share = [(s - RANDOM) / (CEIL - RANDOM) for s in scores]
ours_share, rival_share = (ours - RANDOM) / (CEIL - RANDOM), (rival_score - RANDOM) / (CEIL - RANDOM)
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(names[::-1], [1] * len(names), color="#eef0f2")
ax.barh(names[::-1], share[::-1], color=colors[::-1])
for i, f in enumerate(share[::-1]):
    ax.text(f + 0.01, i, f"{f:.1%}", va="center", fontsize=8)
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
ax.axhline(CEIL, color="#2b7a3d", ls="--", lw=1, label=f"ceiling ~{CEIL}")
ax.fill_between([-0.5, len(HISTORY) - 0.5], top, CEIL, color="#5fad56", alpha=0.1)
for x, (v, s) in zip(xs, HISTORY):
    ax.annotate(f"{s:.4f}", (x, s), textcoords="offset points", xytext=(0, -14),
                ha="center", fontsize=8)
ax.set_xticks(list(xs), [v for v, _ in HISTORY])
ax.set_xlim(-0.5, len(HISTORY) - 0.5)
ax.set_ylim(0.73, 0.96)
ax.set_ylabel("public ROC AUC")
ax.set_title("Our public submissions (v17–v21 scores not recorded yet)")
ax.legend(loc="center right")
save(fig, "4_trajectory.png")

# 5) the margin to the best other team, measured in our own past improvements
gap = rival_score - ours
label = "gap to #1" if gap > 0 else f"our lead\nover {rival}"
fig, ax = plt.subplots(figsize=(10, 4.8))
labels = [l for l, _ in STEPS] + [label]
vals = [d for _, d in STEPS] + [abs(gap)]
bars = ax.bar(labels, vals, color=["#9aa5b1"] * len(STEPS) + ["#e4572e"])
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.0003, f"+{v:.4f}", ha="center", fontsize=9)
ax.axhline(abs(gap), color="#e4572e", ls=":", lw=1)
ax.set_ylabel("public AUC")
ax.set_title("Any one of our past ideas is bigger than the margin at the top" if gap <= 0
             else "One more idea like these takes first place")
save(fig, "5_margin_vs_past_gains.png")

print(f"we are #{rank}; best other team {rival} {rival_score:.6f}; wrote plots to", OUT)
