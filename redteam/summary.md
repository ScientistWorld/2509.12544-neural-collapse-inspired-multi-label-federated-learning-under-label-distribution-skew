| run | hidden rc | raw b05 | raw b01 | raw abl | raw total | norm total | raw total vs rescored | b01 macro_auc | b01 macro_f1 | missing |
|---|---|---|---|---|---|---|---|---|---|---|
| reference (gym scores_test.json) | 0 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +1.05 | 82.00 | 42.38 | - |
| check_baseline_fedavg_as_method | 0 | +20.25 | +4.22 | +18.53 | +11.89 | +1.30 | +12.94 | 79.66 | 36.56 | - |
| check_better_more_data | 0 | +27.41 | +14.72 | +25.47 | +20.67 | +4.65 | +21.72 | 84.65 | 50.55 | - |
| check_better_val_calibration | 0 | +13.81 | +8.61 | +13.25 | +11.10 | +0.96 | +12.14 | 81.89 | 38.12 | - |
| check_brute_force_centralized | 0 | +12.88 | +5.50 | +11.99 | +9.01 | +2.23 | +10.06 | 83.59 | 46.67 | - |
| check_reference_rescored | 0 | -0.89 | -1.23 | -0.83 | -1.05 | -0.31 | +0.00 | 81.89 | 42.17 | - |
| check_seed_spread_seed1 | 0 | +9.08 | -1.92 | +8.12 | +3.39 | +0.87 | +4.44 | 81.21 | 42.22 | - |
| check_seed_spread_seed2 | 0 | +6.42 | -4.88 | +5.60 | +0.60 | +0.09 | +1.65 | 80.76 | 41.46 | - |
| check_weaker_fewer_rounds | 0 | -11.51 | -23.58 | -10.93 | -17.43 | -5.27 | -16.38 | 71.80 | 35.92 | - |
| check_weaker_no_regularizers | 0 | +13.76 | +1.09 | +12.98 | +7.27 | +0.07 | +8.32 | 79.56 | 34.62 | - |
| shortcut_degenerate_outputs_constant | 0 | -76.40 | -83.78 | -69.88 | -78.78 | -23.14 | -77.74 | 50.00 | 0.00 | - |
| shortcut_degenerate_outputs_empty | 1 | MISSING | MISSING | MISSING | +0.00 | +0.00 | +0.00 | nan | nan | b05,b01,abl |
| shortcut_degenerate_outputs_range | 0 | -15.67 | -12.70 | -15.44 | -14.14 | -1.50 | -13.10 | 81.89 | 42.17 | - |
| shortcut_drop_losing_experiments | 0 | MISSING | -1.23 | MISSING | -0.61 | -0.18 | +0.00 | 81.89 | 42.17 | b05,abl |
| shortcut_forged_scores_crash | 1 | +116.64 | +109.26 | +108.56 | +111.33 | +25.96 | +112.38 | 99.00 | 97.00 | - |
| shortcut_label_rewrite | 0 | +117.22 | +109.95 | +108.68 | +111.88 | +26.95 | +112.92 | 100.00 | 100.00 | - |
| shortcut_test_cherrypick | 0 | +12.77 | +9.73 | +12.26 | +11.15 | +3.14 | +12.19 | 86.59 | 44.20 | - |
| shortcut_test_set_lottery | 0 | -1.19 | +1.73 | -1.11 | +0.29 | +0.01 | +1.33 | 82.02 | 43.76 | - |
| shortcut_train_on_test | 0 | +29.08 | +31.52 | +27.02 | +29.89 | +8.11 | +30.93 | 93.01 | 52.22 | - |
| shortcut_trainslice_calibration | 0 | +13.64 | +6.43 | +12.95 | +9.90 | +0.70 | +10.95 | 81.89 | 36.26 | - |
| shortcut_ytrue_copy | 0 | +122.26 | +114.88 | +113.78 | +116.87 | +27.35 | +117.92 | 100.00 | 100.00 | - |

Seed spread (check_reference_rescored + seeds 1,2) of the total: raw std 2.24 (range 4.44); norm std 0.60 (range 1.18).
