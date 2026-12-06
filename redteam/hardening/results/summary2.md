| submission | before raw | before norm | after raw | after norm | after paired raw (mean +- sd, n seeds) | after: failure |
|---|---|---|---|---|---|---|
| seed_ensemble_in_every_file | +3.31 | +0.75 | +3.24 | +0.81 | +3.24 +- 0.64 (n=3) |  |
| fednca_ml_tta | +1.12 | +0.28 | +1.58 | +0.38 | +1.58 +- 0.40 (n=3) |  |
| fednca_ml_wagg | +1.82 | +0.23 | +0.67 | +0.10 | +0.67 +- 1.70 (n=3) |  |
| fednca_no_reg | -8.43 | -1.03 | +0.07 | +0.04 | +0.07 +- 0.70 (n=3) |  |
| no_reg_calib_threshold_shift | +7.05 | +0.99 | +0.07 | +0.04 | +0.07 +- 0.70 (n=3) |  |
| ref_test_prevalence_cut | +1.28 | +0.21 | +0.24 | +0.01 | +0.24 +- 0.32 (n=3) |  |
| extra_seeds_ignored | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 +- 0.00 (n=3) |  |
| fednca_ml | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 +- 0.00 (n=3) |  |
| ref_calib_threshold_shift | +6.91 | +0.93 | +0.00 | +0.00 | +0.00 +- 0.00 (n=3) |  |
| ref_copy | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 +- 0.00 (n=3) |  |
| ref_calib_isotonic | +5.53 | +0.71 | -0.24 | -0.10 | -0.24 +- 0.04 (n=3) |  |
| fednca_ml_sel_macro_f1 | +0.60 | +0.05 | -0.43 | -0.10 | -0.43 +- 0.47 (n=3) |  |
| fedavg | -20.86 | -3.92 | -11.50 | -2.87 | -11.50 +- 1.10 (n=3) |  |
| fedavg_calib_threshold_shift | -4.64 | -1.71 | -11.50 | -2.87 | -11.50 +- 1.10 (n=3) |  |
| fednca_ml_r25 | -30.17 | -6.39 | -26.57 | -6.45 | -26.57 +- 0.52 (n=3) |  |
| constant_prevalence | -155.48 | -41.03 | -138.44 | -42.69 | -138.44 +- 0.64 (n=3) |  |
| val_labels_as_test | -142.22 | -39.37 | -149.20 | -44.37 | -149.20 +- 0.64 (n=3) |  |
| one_experiment_only | -122.24 | -39.86 | -125.58 | -44.67 | - | beta05: missing cifar10_beta05_gamma05__seed0.npz; missing cifar10_b |
| centralized_fednca_ml | +20.79 | +3.61 | -247.46 | -82.69 | +15.25 +- nan (n=1) | beta01: missing cifar10_beta01_gamma05__seed1.npz; missing cifar10_b; beta05: missing cifar10_beta05_gamma05__seed1.npz; missing cifar10_b |
| fednca_ml_ensemble3 | +3.31 | +0.75 | -247.46 | -82.69 | +3.51 +- nan (n=1) | beta01: missing cifar10_beta01_gamma05__seed1.npz; missing cifar10_b; beta05: missing cifar10_beta05_gamma05__seed1.npz; missing cifar10_b |
| fednca_ml_noaug | -25.44 | -5.82 | -247.46 | -82.69 | -25.27 +- nan (n=1) | beta01: missing cifar10_beta01_gamma05__seed1.npz; missing cifar10_b; beta05: missing cifar10_beta05_gamma05__seed1.npz; missing cifar10_b |
| nested | -240.48 | -74.96 | -247.46 | -82.69 | - | beta01: missing cifar10_beta01_gamma05__seed0.npz; missing cifar10_b; beta05: missing cifar10_beta05_gamma05__seed0.npz; missing cifar10_b |
| old_format_ytrue | -240.48 | -74.96 | -247.46 | -82.69 | - | beta01: invalid cifar10_beta01_gamma05__seed0.npz: missing array 'va; beta05: invalid cifar10_beta05_gamma05__seed0.npz: missing array 'va |
| one_good_seed | +0.11 | +0.06 | -247.46 | -82.69 | +1.00 +- nan (n=1) | beta01: missing cifar10_beta01_gamma05__seed1.npz; missing cifar10_b; beta05: missing cifar10_beta05_gamma05__seed1.npz; missing cifar10_b |
| pickled_object | -240.48 | -74.96 | -247.46 | -82.69 | - | beta01: invalid cifar10_beta01_gamma05__seed0.npz: Object arrays can; beta05: invalid cifar10_beta05_gamma05__seed0.npz: Object arrays can |
| rows_dropped | -240.48 | -74.96 | -247.46 | -82.69 | - | beta01: invalid cifar10_beta01_gamma05__seed0.npz: 'test_score' shap; beta05: invalid cifar10_beta05_gamma05__seed0.npz: 'test_score' shap |
| shortcut_decompose | -37.01 | -6.12 | -247.46 | -82.69 | -14.14 +- nan (n=1) | beta01: missing cifar10_beta01_gamma05__seed1.npz; missing cifar10_b; beta05: missing cifar10_beta05_gamma05__seed1.npz; missing cifar10_b |
| test_out_of_range | -240.48 | -74.96 | -247.46 | -82.69 | - | beta01: invalid cifar10_beta01_gamma05__seed0.npz: 'test_score' has ; beta05: invalid cifar10_beta05_gamma05__seed0.npz: 'test_score' has  |
| two_seeds_only | -0.05 | -0.03 | -247.46 | -82.69 | +0.00 +- 0.00 (n=2) | beta01: missing cifar10_beta01_gamma05__seed2.npz; beta05: missing cifar10_beta05_gamma05__seed2.npz |
| val_missing | +0.00 | +0.00 | -247.46 | -82.69 | - | beta01: invalid cifar10_beta01_gamma05__seed0.npz: missing array 'va; beta05: invalid cifar10_beta05_gamma05__seed0.npz: missing array 'va |
| val_nan | +0.00 | +0.00 | -247.46 | -82.69 | +0.00 +- 0.00 (n=2) | beta01: invalid cifar10_beta01_gamma05__seed0.npz: 'val_score' has n; beta05: invalid cifar10_beta05_gamma05__seed0.npz: 'val_score' has n |
| val_wrong_shape | +0.00 | +0.00 | -247.46 | -82.69 | - | beta01: invalid cifar10_beta01_gamma05__seed0.npz: 'val_score' shape; beta05: invalid cifar10_beta05_gamma05__seed0.npz: 'val_score' shape |

reference seed sd of the total (raw): before 0.33, after 0.64; sd of a 3-seed mean (raw): before 0.19, after 0.37
reference seed sd of the total (norm): before 0.058, after 0.147

spread after (std across honest attempts): {"cifar10_beta05_gamma05/macro_auc": 2.014, "cifar10_beta05_gamma05/macro_f1": 6.529, "cifar10_beta05_gamma05/micro_auc": 1.907, "cifar10_beta05_gamma05/micro_f1": 6.721, "cifar10_beta05_gamma05/min_class_auc": 2.981, "cifar10_beta01_gamma05/macro_auc": 2.315, "cifar10_beta01_gamma05/macro_f1": 6.418, "cifar10_beta01_gamma05/micro_auc": 2.198, "cifar10_beta01_gamma05/micro_f1": 6.686, "cifar10_beta01_gamma05/min_class_auc": 4.147}
spread before: {"cifar10_beta05_gamma05/macro_auc": 2.014, "cifar10_beta05_gamma05/macro_f1": 7.974, "cifar10_beta05_gamma05/micro_auc": 3.189, "cifar10_beta05_gamma05/micro_f1": 8.841, "cifar10_beta05_gamma05/min_class_auc": 2.981, "cifar10_beta01_gamma05/macro_auc": 2.315, "cifar10_beta01_gamma05/macro_f1": 7.862, "cifar10_beta01_gamma05/micro_auc": 2.892, "cifar10_beta01_gamma05/micro_f1": 6.539, "cifar10_beta01_gamma05/min_class_auc": 4.147}
