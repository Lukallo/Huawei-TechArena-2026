"""Same rules, R3/R4 population with repeat history: split the R3 window at w0 + k days; history = all feedback before
the split (incl. early-window repeats), targets = picks after the split."""
import json, sys
from pathlib import Path
import polars as pl
sys.path.insert(0, str(Path(__file__).parent))
import rules_eval as RE
ROOT = Path(__file__).resolve().parents[2]
w0, w1 = json.loads((ROOT / "phase-2-round-3-input/round_config.json").read_text())["window"]
orig = json.loads
for k in (2, 3):
    split = w0 + k * 86400
    RE.json.loads = lambda s, split=split: {"window": [split, w1]}
    print(f"--- split at window day {k}")
    RE.run(3, ROOT / "phase-2-round-4-input/feedback_long.parquet")
