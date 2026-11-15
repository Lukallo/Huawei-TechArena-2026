p='solution.py'; s=open(p,encoding='utf-8').read()
old="""                else:                                  # cold user -> random available item (intentionally dumb)
                    ai = np.flatnonzero(avail)
                    recs[r.rowid] = cat_items[rng.choice(ai) if ai.size else rng.integers(len(cat_items))]"""
new="""                else:                                  # cold user -> most-clicked feedback item valid at row time
                    ai = np.flatnonzero(avail)
                    if ai.size:
                        recs[r.rowid] = cat_items[ai[np.argmax(pop[ai])]]
                    else:
                        recs[r.rowid] = cat_items[int(np.argmax(pop))]"""
assert old in s; s=s.replace(old,new)
old2="    cat_vi = torch.tensor("
new2="    _pc = clk.itemID.value_counts(); pop = np.array([_pc.get(it, 0) for it in cat_items], dtype=np.float64)\n    pop = pop - 1e-9 * np.arange(len(pop))   # deterministic tie-break\n    cat_vi = torch.tensor("
assert s.count(old2)==1; s=s.replace(old2,new2)
open(p,'w',encoding='utf-8',newline='\n').write(s)
