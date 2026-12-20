import json
from datetime import date
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import data_processor as dp


def train_atmosphere_model(data_bundle):
    """
    Trains a GradientBoostingRegressor as an explicit surrogate model
    approximating the analytical atmosphere heuristic
    (0.5 * retention_prob + 0.5 * stability_score).
    """
    print("☁️ [Trainer] Training Atmosphere surrogate model...")
    df = data_bundle['train_df']
    ret = df['retention_prob'].fillna(df['retention_prob'].median()).fillna(0)
    stab = df['stability_score'].fillna(df['stability_score'].median()).fillna(0)
    target = (0.5 * ret) + (0.5 * stab)
    features = ['pl_eqt', 'pl_insol', 'pl_dens', 'escape_vel', 'retention_prob', 'stability_score', 'st_teff', 'st_rad']
    X = df[features].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = GradientBoostingRegressor(n_estimators=200, max_depth=4, random_state=42)
    model.fit(X_scaled, target)
    return {"model": model, "scaler": scaler, "features": features}


def train_orbit_model(data_bundle):
    print("🪐 [Trainer] Training Orbit model...")
    features = ['pl_orbper', 'pl_orbsmax', 'pl_orbeccen', 'pl_ratdor', 'sy_pnum', 'st_mass', 'tidal_lock_proxy', 'mass_ratio']
    X_train = data_bundle['X_train'][features]
    y_train = data_bundle['y_train']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    model = RandomForestClassifier(n_estimators=200, max_depth=7, class_weight="balanced", random_state=42)
    model.fit(X_scaled, y_train)
    return {"model": model, "scaler": scaler, "features": features}


def train_surface_model(data_bundle):
    print("🌡️ [Trainer] Training Surface model...")
    features = ['pl_insol', 'pl_eqt', 'pl_dens', 'density_ratio', 'pl_ratror', 'st_teff', 'st_rad', 'st_lum', 'temp_diff_norm']
    X_train = data_bundle['X_train'][features]
    y_train = data_bundle['y_train']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    base_svm = SVC(kernel='rbf', C=0.8, probability=True, random_state=42)
    model = CalibratedClassifierCV(base_svm, method='sigmoid', cv=3)
    model.fit(X_scaled, y_train)
    return {"model": model, "scaler": scaler, "features": features}


def _predict_base_models(atmosphere_model, orbit_model, surface_model, X_df):
    if len(atmosphere_model['features']) == 0:
        p1 = np.full(len(X_df), atmosphere_model['constant_pred'])
    else:
        a1_in = atmosphere_model['scaler'].transform(
            X_df.reindex(columns=atmosphere_model['features']).fillna(0)
        )
        p1 = atmosphere_model['model'].predict(a1_in)

    a2_in = orbit_model['scaler'].transform(
        X_df.reindex(columns=orbit_model['features']).fillna(0)
    )
    p2 = orbit_model['model'].predict_proba(a2_in)[:, 1]

    a3_in = surface_model['scaler'].transform(
        X_df.reindex(columns=surface_model['features']).fillna(0)
    )
    p3 = surface_model['model'].predict_proba(a3_in)[:, 1]

    return np.column_stack((p1, p2, p3))


def analyze_planet(planet_dict, models, is_earth_control=None, impute_medians=None):
    """
    Shared single-planet inference used by CLI, offline CLI, and Streamlit app.
    """
    df_single = pd.DataFrame([planet_dict])
    df_eng = dp.apply_physics_engine(df_single, impute_medians=impute_medians).iloc[0]

    X_meta = _predict_base_models(
        models['atmosphere'], models['orbit'], models['surface'], pd.DataFrame([df_eng])
    )
    s1, s2, s3 = float(X_meta[0, 0]), float(X_meta[0, 1]), float(X_meta[0, 2])
    raw_score = float(models['meta_model'].predict_proba(X_meta)[0][1])

    if is_earth_control is None:
        is_earth_control = "Earth" in str(planet_dict.get('pl_name', ''))
    final = raw_score if is_earth_control else raw_score * dp.NON_EARTH_SCORE_CAP

    return {
        "name": planet_dict.get('pl_name', 'Unknown'),
        "scores": {"Atmos": s1, "Orbit": s2, "Surface": s3, "Raw": raw_score, "Final": final},
        "physics": df_eng,
    }


def _compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "confusion_matrix": cm,
    }


def train_meta_model(atmosphere_model, orbit_model, surface_model, data_bundle):
    """
    Fits the meta-model using 5-fold out-of-fold (OOF) predictions on X_train,
    with SMOTE applied strictly inside each training fold.
    """
    print("🔗 [Trainer] Training Meta-model on 5-fold OOF predictions...")
    X_train = data_bundle['X_train']
    y_train = data_bundle['y_train']
    train_df = data_bundle['train_df']

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_meta = np.zeros((len(X_train), 3))

    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr_fold = X_train.iloc[train_idx]
        y_tr_fold = y_train.iloc[train_idx]
        X_val_fold = X_train.iloc[val_idx]
        train_df_fold = train_df.iloc[train_idx]

        smote = SMOTE(random_state=42, k_neighbors=5)
        X_tr_res, y_tr_res = smote.fit_resample(X_tr_fold, y_tr_fold)

        fold_bundle = {
            "X_train": X_tr_res,
            "y_train": y_tr_res,
            "train_df": train_df_fold,
        }
        m_atmos = train_atmosphere_model(fold_bundle)
        m_orbit = train_orbit_model(fold_bundle)
        m_surface = train_surface_model(fold_bundle)

        oof_meta[val_idx] = _predict_base_models(m_atmos, m_orbit, m_surface, X_val_fold)

    meta_model = LogisticRegression(class_weight='balanced', random_state=42)
    meta_model.fit(oof_meta, y_train)
    print(f"   Trust Weights -> Atmos: {meta_model.coef_[0][0]:.2f} | Orbit: {meta_model.coef_[0][1]:.2f} | Surface: {meta_model.coef_[0][2]:.2f}")
    return meta_model


def train_and_evaluate(data_bundle, results_path="evaluation_results.json"):
    """
    Full leak-free training and evaluation pipeline:
    1. 5-fold OOF stacking for the meta-model (SMOTE inside training folds only).
    2. Refit base models on full training set (SMOTE on X_train only).
    3. Evaluate ensemble, labeling-rule baseline, and single-model baseline on untouched X_test.
    4. Compute calibration curve & Brier score on X_test.
    5. Save metrics to results_path and print a summary table.
    """
    X_train = data_bundle['X_train']
    y_train = data_bundle['y_train']
    X_test = data_bundle['X_test']
    y_test = data_bundle['y_test']
    train_df = data_bundle['train_df']
    test_df = data_bundle['test_df']

    # 1. OOF meta-model
    meta_model = train_meta_model(None, None, None, data_bundle)

    # 2. Refit base models on full training set (SMOTE on X_train only)
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    full_train_bundle = {
        "X_train": X_train_res,
        "y_train": y_train_res,
        "train_df": train_df,
    }
    m_atmos = train_atmosphere_model(full_train_bundle)
    m_orbit = train_orbit_model(full_train_bundle)
    m_surface = train_surface_model(full_train_bundle)

    # 3. Evaluate Stacked Ensemble on untouched X_test
    X_meta_test = _predict_base_models(m_atmos, m_orbit, m_surface, X_test)
    y_prob_raw = meta_model.predict_proba(X_meta_test)[:, 1]
    y_prob_capped = y_prob_raw * dp.NON_EARTH_SCORE_CAP
    ensemble_metrics = _compute_metrics(y_test, y_prob_raw)

    # 4. Baseline (a): Labeling rule applied directly to test_df
    y_rule = dp.apply_label_logic(test_df).astype(float)
    baseline_rule_metrics = _compute_metrics(y_test, y_rule)

    # 5. Baseline (b): Single RandomForestClassifier trained on all 22 features
    scaler_all = StandardScaler()
    X_train_all_scaled = scaler_all.fit_transform(X_train_res)
    X_test_all_scaled = scaler_all.transform(X_test)
    rf_single = RandomForestClassifier(
        n_estimators=200, max_depth=7, class_weight="balanced", random_state=42
    )
    rf_single.fit(X_train_all_scaled, y_train_res)
    y_prob_single = rf_single.predict_proba(X_test_all_scaled)[:, 1]
    baseline_single_metrics = _compute_metrics(y_test, y_prob_single)

    # 6. Calibration curve check on X_test
    prob_true_raw, prob_pred_raw = calibration_curve(y_test, y_prob_raw, n_bins=10, strategy='uniform')
    prob_true_cap, prob_pred_cap = calibration_curve(y_test, y_prob_capped, n_bins=10, strategy='uniform')
    calibration = {
        "raw": {
            "brier_score": float(brier_score_loss(y_test, y_prob_raw)),
            "prob_true": prob_true_raw.tolist(),
            "prob_pred": prob_pred_raw.tolist(),
        },
        "capped_0.85": {
            "brier_score": float(brier_score_loss(y_test, y_prob_capped)),
            "prob_true": prob_true_cap.tolist(),
            "prob_pred": prob_pred_cap.tolist(),
        },
    }

    results = {
        "test_size": int(len(y_test)),
        "positive_count_test": int(y_test.sum()),
        "stacked_ensemble": ensemble_metrics,
        "baseline_labeling_rule": baseline_rule_metrics,
        "baseline_single_rf": baseline_single_metrics,
        "calibration": calibration,
    }

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 68)
    print("📊 FINAL TEST SET EVALUATION (Untouched 20% Holdout)")
    print("=" * 68)
    print(f"{'Model':<28} {'Prec':>8} {'Rec':>8} {'F1':>8} {'PR-AUC':>8}")
    print("-" * 68)
    for name, key in [
        ("Stacked Ensemble", "stacked_ensemble"),
        ("Baseline (a): Label Rule", "baseline_labeling_rule"),
        ("Baseline (b): Single RF", "baseline_single_rf"),
    ]:
        m = results[key]
        print(f"{name:<28} {m['precision']:>8.3f} {m['recall']:>8.3f} {m['f1']:>8.3f} {m['pr_auc']:>8.3f}")
    print("-" * 68)
    print(f"Confusion Matrix (Ensemble): {ensemble_metrics['confusion_matrix']}")
    print(f"Brier Score (Raw / Capped):  {calibration['raw']['brier_score']:.4f} / {calibration['capped_0.85']['brier_score']:.4f}")
    print(f"Saved full results to {results_path}")

    models = {
        "atmosphere": m_atmos,
        "orbit": m_orbit,
        "surface": m_surface,
        "meta_model": meta_model,
    }
    return models, results


ABLATION_EXCLUDED_FEATURES = {
    "pl_rade_imputed",  # directly defines planet_type
    "pl_insol",         # directly thresholded in apply_label_logic
    "pl_eqt",           # directly thresholded in apply_label_logic
    "temp_diff_norm",   # derived from pl_eqt
    "escape_vel",       # derived from pl_masse_imputed and pl_rade_imputed
    "retention_prob",   # derived from escape_vel and pl_eqt
    "stability_score",  # derived from pl_eqt and pl_orbeccen
}


def run_ablation_experiment(data_bundle, full_results=None, results_path="ablation_results.json", excluded_features=None):
    """
    Retrains the full 5-fold OOF stacked ensemble with excluded_features removed,
    using the exact same train/test split.
    """
    excl = set(excluded_features) if excluded_features is not None else ABLATION_EXCLUDED_FEATURES
    X_train = data_bundle['X_train']
    y_train = data_bundle['y_train']
    X_test = data_bundle['X_test']
    y_test = data_bundle['y_test']
    train_df = data_bundle['train_df']

    atmos_feats = [f for f in ['pl_eqt', 'pl_insol', 'pl_dens', 'escape_vel', 'retention_prob', 'stability_score', 'st_teff', 'st_rad'] if f not in excl]
    orbit_feats = [f for f in ['pl_orbper', 'pl_orbsmax', 'pl_orbeccen', 'pl_ratdor', 'sy_pnum', 'st_mass', 'tidal_lock_proxy', 'mass_ratio'] if f not in excl]
    surface_feats = [f for f in ['pl_insol', 'pl_eqt', 'pl_dens', 'density_ratio', 'pl_ratror', 'st_teff', 'st_rad', 'st_lum', 'temp_diff_norm'] if f not in excl]

    def _fit_ablation_base(X_tr_res, y_tr_res, train_df_fold):
        # Atmosphere
        ret = train_df_fold['retention_prob'].fillna(train_df_fold['retention_prob'].median()).fillna(0)
        stab = train_df_fold['stability_score'].fillna(train_df_fold['stability_score'].median()).fillna(0)
        target = (0.5 * ret) + (0.5 * stab)
        if len(atmos_feats) == 0:
            atmos_dict = {"model": None, "scaler": None, "features": [], "constant_pred": float(target.mean())}
        else:
            s_a = StandardScaler()
            m_a = GradientBoostingRegressor(n_estimators=200, max_depth=4, random_state=42)
            m_a.fit(s_a.fit_transform(train_df_fold[atmos_feats].fillna(0)), target)
            atmos_dict = {"model": m_a, "scaler": s_a, "features": atmos_feats}

        # Orbit
        s_o = StandardScaler()
        m_o = RandomForestClassifier(n_estimators=200, max_depth=7, class_weight="balanced", random_state=42)
        m_o.fit(s_o.fit_transform(X_tr_res[orbit_feats]), y_tr_res)

        # Surface
        s_s = StandardScaler()
        m_s = CalibratedClassifierCV(SVC(kernel='rbf', C=0.8, probability=True, random_state=42), method='sigmoid', cv=3)
        m_s.fit(s_s.fit_transform(X_tr_res[surface_feats]), y_tr_res)

        return (
            atmos_dict,
            {"model": m_o, "scaler": s_o, "features": orbit_feats},
            {"model": m_s, "scaler": s_s, "features": surface_feats},
        )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_meta = np.zeros((len(X_train), 3))
    for train_idx, val_idx in skf.split(X_train, y_train):
        smote = SMOTE(random_state=42, k_neighbors=5)
        X_tr_res, y_tr_res = smote.fit_resample(X_train.iloc[train_idx], y_train.iloc[train_idx])
        m_a, m_o, m_s = _fit_ablation_base(X_tr_res, y_tr_res, train_df.iloc[train_idx])
        oof_meta[val_idx] = _predict_base_models(m_a, m_o, m_s, X_train.iloc[val_idx])

    meta_model = LogisticRegression(class_weight='balanced', random_state=42)
    meta_model.fit(oof_meta, y_train)

    smote = SMOTE(random_state=42, k_neighbors=5)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    m_a, m_o, m_s = _fit_ablation_base(X_train_res, y_train_res, train_df)

    X_meta_test = _predict_base_models(m_a, m_o, m_s, X_test)
    y_prob_ablation = meta_model.predict_proba(X_meta_test)[:, 1]
    ablation_metrics = _compute_metrics(y_test, y_prob_ablation)

    output = {
        "excluded_features": sorted(excl),
        "ablation_ensemble": ablation_metrics,
        "full_ensemble": full_results["stacked_ensemble"] if full_results else None,
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("\n" + "=" * 68)
    print("🧪 ABLATION EXPERIMENT (Label-Defining & Derived Features Removed)")
    print("=" * 68)
    print(f"{'Model':<28} {'Prec':>8} {'Rec':>8} {'F1':>8} {'PR-AUC':>8}")
    print("-" * 68)
    if full_results and "stacked_ensemble" in full_results:
        fm = full_results["stacked_ensemble"]
        print(f"{'Full Stacked Ensemble':<28} {fm['precision']:>8.3f} {fm['recall']:>8.3f} {fm['f1']:>8.3f} {fm['pr_auc']:>8.3f}")
    am = ablation_metrics
    print(f"{'Ablation (No Circular Feat)':<28} {am['precision']:>8.3f} {am['recall']:>8.3f} {am['f1']:>8.3f} {am['pr_auc']:>8.3f}")
    print("-" * 68)
    print(f"Saved ablation results to {results_path}")
    return output


def save_models(models, path="celesto_models.joblib", data_stamp=None):
    """Persists trained models with a data-date stamp for cache invalidation."""
    payload = {
        "models": models,
        "data_stamp": data_stamp or date.today().isoformat(),
    }
    joblib.dump(payload, path)
    return payload["data_stamp"]


def load_models(path="celesto_models.joblib", expected_stamp=None):
    """Loads persisted models if present and matching expected_stamp."""
    payload = joblib.load(path)
    if expected_stamp is not None and payload.get("data_stamp") != expected_stamp:
        return None
    return payload["models"]
