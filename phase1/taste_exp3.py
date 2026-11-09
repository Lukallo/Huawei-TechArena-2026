from taste_exp import *  # noqa
from taste_exp2 import full_log_cos  # noqa
for r, cc in [(0.4, 0.35), (0.3, 0.35), (0.4, 0.45), (0.3, 0.45), (0.5, 0.45), (0.3, 0.55)]:
    Vn = embed(12, r, cc)
    print(f"row{r} col{cc}: full {within_auc(full_log_cos(Vn)):.4f}", flush=True)
