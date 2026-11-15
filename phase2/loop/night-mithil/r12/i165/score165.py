"""#165 scoring on round 2: cold rows, fresh vs MDW5 (reuses r10/i162b/score.py's loading and stats)."""
import sys; sys.argv = ["x", sys.argv[1]]
src = open("/home/user/ta/night-mithil/phase2/loop/night-mithil/r10/i162b/score.py").read().split('print(f"clicked rows')[0]
exec(src)
c = R.cold.to_numpy(); h = R.half.to_numpy(); chg = (R.fresh != R.MDW5).to_numpy()
print(f"cold clicked rows {c.sum():,} of {len(R):,}; changed cold rows {(chg & c).sum():,} ({(chg & c).sum() / max(c.sum(), 1):.1%}); changed warm rows {(chg & ~c).sum():,}")
print(f"cold LB: MDW5 {lb('MDW5', c)[0]:.4f}  fresh {lb('fresh', c)[0]:.4f}")
print(f"fresh - MDW5 on cold rows: {f(diff('fresh', 'MDW5', c))}  halves {100*diff('fresh','MDW5',c & (h==0))[0]:+.2f} / {100*diff('fresh','MDW5',c & (h==1))[0]:+.2f}")
print(f"both-on h2h on cold rows: {f(h2h('fresh', 'MDW5', c))}")
print(f"all rows: {f(diff('fresh', 'MDW5'))}")
print("top cold picks MDW5:", R.MDW5[c].value_counts().head(3).to_dict()); print("top cold picks fresh:", R.fresh[c].value_counts().head(3).to_dict())
