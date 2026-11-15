./run_cfg.sh default def_c152 '{"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round", "warm_early_h": 36, "alt_hits": ["itm_ec1704e050af0e1a5138d716efb34042", "itm_80aaf0d0c7b07f6e4f37baa26c3e94ad"]}'
./run_cfg.sh rank rank_c152 '{"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round", "warm_early_h": 36, "alt_hits": ["itm_80aaf0d0c7b07f6e4f37baa26c3e94ad", "itm_ec1704e050af0e1a5138d716efb34042"]}'
./run_cfg.sh rank rank_c152x '{"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round", "warm_early_h": 36, "alt_hits": ["itm_ec1704e050af0e1a5138d716efb34042", "itm_80aaf0d0c7b07f6e4f37baa26c3e94ad"]}'
./run_cfg.sh orig orig_c152 '{"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round", "warm_early_h": 36, "alt_hits": ["itm_ec1704e050af0e1a5138d716efb34042", "itm_80aaf0d0c7b07f6e4f37baa26c3e94ad"]}'
touch build/RUNS2_DONE
