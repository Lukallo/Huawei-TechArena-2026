./run_cfg.sh default def_c151 '{"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round"}'
./run_cfg.sh default def_c152b '{"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round", "warm_early_h": 36}'
./run_cfg.sh rank rank_c152b '{"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round", "warm_early_h": 36}'
./run_cfg.sh orig orig_c152b '{"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round", "warm_early_h": 36}'
touch build/RUNS1_DONE
