import json
import warnings
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

import data_processor as dp
import agent_trainer as at

warnings.filterwarnings("ignore")

TIER1_EXCLUDED = sorted(at.ABLATION_EXCLUDED_FEATURES)
TIER2_EXCLUDED = sorted(at.ABLATION_EXCLUDED_FEATURES | {"st_teff", "st_rad", "pl_orbsmax"})
TIER3_EXCLUDED = sorted(
    set(TIER2_EXCLUDED)
    | {"pl_dens", "density_ratio", "pl_masse_imputed", "mass_ratio", "st_lum", "pl_orbper"}
)

FEATURES = [
    'pl_orbper', 'pl_orbsmax', 'pl_orbeccen', 'pl_ratdor', 'sy_pnum',
    'tidal_lock_proxy', 'pl_dens', 'pl_insol', 'pl_eqt', 'pl_ratror',
    'density_ratio', 'pl_masse_imputed', 'pl_rade_imputed', 'mass_ratio',
    'st_teff', 'st_rad', 'st_mass', 'st_lum', 'temp_diff_norm',
    'escape_vel', 'retention_prob', 'stability_score'
]

BASE_ATMOS = ['pl_eqt', 'pl_insol', 'pl_dens', 'escape_vel', 'retention_prob', 'stability_score', 'st_teff', 'st_rad']
BASE_ORBIT = ['pl_orbper', 'pl_orbsmax', 'pl_orbeccen', 'pl_ratdor', 'sy_pnum', 'st_mass', 'tidal_lock_proxy', 'mass_ratio']
BASE_SURFACE = ['pl_insol', 'pl_eqt', 'pl_dens', 'density_ratio', 'pl_ratror', 'st_teff', 'st_rad', 'st_lum', 'temp_diff_norm']


def tier_feature_lists(excl):
    excl_set = set(excl)
    return {
        "atmosphere": [f for f in BASE_ATMOS if f not in excl_set],
        "orbit": [f for f in BASE_ORBIT if f not in excl_set],
        "surface": [f for f in BASE_SURFACE if f not in excl_set],
        "single_rf": [f for f in FEATURES if f not in excl_set],
    }


def eval_metrics(y_true, y_prob, thresh=0.5):
    y_pred = (np.asarray(y_prob) >= thresh).astype(int)
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
    }


def summarize_folds(fold_list):
    keys = ["precision", "recall", "f1", "pr_auc"]
    out = {}
    for k in keys:
        vals = [f[k] for f in fold_list]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out


def compute_fp_threshold_proximity(df_all, y_all, oof_probs_all_repeats, thresh=0.5):
    """
    Over all OOF false positives across all repeats at `thresh`,
    compute fraction within 10% and 20% of each rule threshold, and fraction near none.
    """
    fp_rows = []
    for probs in oof_probs_all_repeats:
        fp_mask = (probs >= thresh) & (y_all.values == 0)
        fp_rows.append(df_all.loc[fp_mask, ["pl_rade_imputed", "pl_insol", "pl_eqt"]])
    fp_all = pd.concat(fp_rows, ignore_index=True)
    n_fp = len(fp_all)
    if n_fp == 0:
        return {"n_false_positives": 0}

    def near(series, target, pct):
        return (series - target).abs() <= (pct * target)

    res = {"n_false_positives": int(n_fp)}
    for pct_label, pct in [("within_10pct", 0.10), ("within_20pct", 0.20)]:
        r_near = near(fp_all["pl_rade_imputed"], 1.75, pct)
        i_low = near(fp_all["pl_insol"], 0.35, pct)
        i_high = near(fp_all["pl_insol"], 1.7, pct)
        t_low = near(fp_all["pl_eqt"], 180.0, pct)
        t_high = near(fp_all["pl_eqt"], 310.0, pct)
        any_near = r_near | i_low | i_high | t_low | t_high
        res[pct_label] = {
            "radius_1.75": float(r_near.mean()),
            "insol_0.35": float(i_low.mean()),
            "insol_1.7": float(i_high.mean()),
            "eqt_180": float(t_low.mean()),
            "eqt_310": float(t_high.mean()),
            "near_none": float((~any_near).mean()),
        }
    return res


def main():
    df_raw = dp.fetch_and_clean_data()
    df = df_raw.copy()
    df["habitable_candidate"] = dp.apply_label_logic(df)
    X_all = df[FEATURES]
    y_all = df["habitable_candidate"]

    n_splits, n_repeats = 5, 2
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)

    results_folds = {
        "prevalence_baseline": [],
        "logreg_all": [],
        "rf_all": [],
        "stack_all": [],
        "rf_tier1": [],
        "stack_tier1": [],
        "rf_tier2": [],
        "stack_tier2": [],
        "rf_tier3": [],
        "stack_tier3": [],
    }

    oof_probs_repeats = [np.zeros(len(df)) for _ in range(n_repeats)]
    brier_folds = []

    for fold_idx, (tr_idx, te_idx) in enumerate(rskf.split(X_all, y_all)):
        rep_idx = fold_idx // n_splits
        X_tr_raw, y_tr = X_all.iloc[tr_idx], y_all.iloc[tr_idx]
        X_te_raw, y_te = X_all.iloc[te_idx], y_all.iloc[te_idx]
        tr_df, te_df = df.iloc[tr_idx], df.iloc[te_idx]

        meds = X_tr_raw.median()
        X_tr = X_tr_raw.fillna(meds)
        X_te = X_te_raw.fillna(meds)

        smote = SMOTE(random_state=42, k_neighbors=5)
        X_tr_res, y_tr_res = smote.fit_resample(X_tr, y_tr)

        dummy = DummyClassifier(strategy="stratified", random_state=42)
        dummy.fit(X_tr, y_tr)
        results_folds["prevalence_baseline"].append(
            eval_metrics(y_te, dummy.predict_proba(X_te)[:, 1])
        )

        sc_lr = StandardScaler()
        lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        lr.fit(sc_lr.fit_transform(X_tr_res), y_tr_res)
        results_folds["logreg_all"].append(
            eval_metrics(y_te, lr.predict_proba(sc_lr.transform(X_te))[:, 1])
        )

        sc_rf = StandardScaler()
        rf = RandomForestClassifier(n_estimators=200, max_depth=7, class_weight="balanced", random_state=42)
        rf.fit(sc_rf.fit_transform(X_tr_res), y_tr_res)
        results_folds["rf_all"].append(
            eval_metrics(y_te, rf.predict_proba(sc_rf.transform(X_te))[:, 1])
        )

        bundle = {"X_train": X_tr, "y_train": y_tr, "train_df": tr_df}
        meta = at.train_meta_model(None, None, None, bundle)
        full_tr_bundle = {"X_train": X_tr_res, "y_train": y_tr_res, "train_df": tr_df}
        m_a = at.train_atmosphere_model(full_tr_bundle)
        m_o = at.train_orbit_model(full_tr_bundle)
        m_s = at.train_surface_model(full_tr_bundle)
        p_stack = meta.predict_proba(at._predict_base_models(m_a, m_o, m_s, X_te))[:, 1]
        results_folds["stack_all"].append(eval_metrics(y_te, p_stack))
        brier_folds.append(float(brier_score_loss(y_te, p_stack)))
        oof_probs_repeats[rep_idx][te_idx] = p_stack

        for tier_name, excl in [("tier1", TIER1_EXCLUDED), ("tier2", TIER2_EXCLUDED), ("tier3", TIER3_EXCLUDED)]:
            keep = [f for f in FEATURES if f not in excl]
            sc_t = StandardScaler()
            rf_t = RandomForestClassifier(n_estimators=200, max_depth=7, class_weight="balanced", random_state=42)
            rf_t.fit(sc_t.fit_transform(X_tr_res[keep]), y_tr_res)
            results_folds[f"rf_{tier_name}"].append(
                eval_metrics(y_te, rf_t.predict_proba(sc_t.transform(X_te[keep]))[:, 1])
            )

            res_ab = at.run_ablation_experiment(
                {"X_train": X_tr, "y_train": y_tr, "X_test": X_te, "y_test": y_te, "train_df": tr_df},
                results_path=f"ablation_{tier_name}_tmp.json",
                excluded_features=excl,
            )
            results_folds[f"stack_{tier_name}"].append(res_ab["ablation_ensemble"])

    summary = {k: summarize_folds(v) for k, v in results_folds.items()}
    fp_proximity = compute_fp_threshold_proximity(df, y_all, oof_probs_repeats, thresh=0.5)

    # Calibration curve across all OOF predictions (uncapped)
    y_all_rep = np.tile(y_all.values, n_repeats)
    probs_all_rep = np.concatenate(oof_probs_repeats)
    prob_true, prob_pred = calibration_curve(y_all_rep, probs_all_rep, n_bins=10, strategy="uniform")

    out = {
        "n_total": int(len(df)),
        "n_positives": int(y_all.sum()),
        "prevalence": float(y_all.mean()),
        "tier_feature_lists": {
            "tier1": tier_feature_lists(TIER1_EXCLUDED),
            "tier2": tier_feature_lists(TIER2_EXCLUDED),
            "tier3": tier_feature_lists(TIER3_EXCLUDED),
        },
        "summary_5x2_cv": summary,
        "fp_threshold_proximity_all_repeats": fp_proximity,
        "calibration_uncapped_oof": {
            "brier_score_mean": float(np.mean(brier_folds)),
            "brier_score_std": float(np.std(brier_folds)),
            "prob_true": prob_true.tolist(),
            "prob_pred": prob_pred.tolist(),
        },
    }
    with open("evaluation_v2_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n=== 5x2 REPEATED STRATIFIED CV SUMMARY ===")
    for name, m in summary.items():
        print(
            f"{name:<22} | "
            f"P={m['precision']['mean']:.3f}±{m['precision']['std']:.3f} | "
            f"R={m['recall']['mean']:.3f}±{m['recall']['std']:.3f} | "
            f"F1={m['f1']['mean']:.3f}±{m['f1']['std']:.3f} | "
            f"PR-AUC={m['pr_auc']['mean']:.3f}±{m['pr_auc']['std']:.3f}"
        )


if __name__ == "__main__":
    main()
