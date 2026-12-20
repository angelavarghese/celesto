import pandas as pd
import numpy as np
from astroquery.nasa_exoplanet_archive import NasaExoplanetArchive
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# Deliberate calibration cap applied to non-Earth candidates to prevent
# overconfident habitability predictions on unverified exoplanets.
NON_EARTH_SCORE_CAP = 0.85

# ==========================================
# 1. CORE PHYSICS ENGINE (Shared Logic)
# ==========================================
IMPUTATION_FLAG_COLS = [
    'pl_eqt', 'pl_insol', 'st_mass', 'pl_rade_imputed', 'pl_masse_imputed',
    'pl_orbper', 'pl_orbsmax', 'pl_orbeccen', 'pl_dens', 'pl_ratdor',
    'st_teff', 'st_rad', 'st_lum'
]

def apply_physics_engine(df, impute_medians=None):
    """
    The Single Source of Truth for Physics Calculations.
    Runs on BOTH training data and single test planets.
    Adds `is_imputed_<col>` flags and optionally applies training-set medians
    (never Earth-like defaults).
    """
    data = df.copy()
    
    # A. MASS & RADIUS STANDARDIZATION (without Earth-like defaults)
    if 'pl_masse_imputed' not in data.columns:
        pl_masse = data['pl_masse'] if 'pl_masse' in data.columns else pd.Series(np.nan, index=data.index)
        pl_massj = data['pl_massj'] * 317.8 if 'pl_massj' in data.columns else pd.Series(np.nan, index=data.index)
        pl_bmasse = data['pl_bmasse'] if 'pl_bmasse' in data.columns else pd.Series(np.nan, index=data.index)
        data['pl_masse_imputed'] = pl_masse.fillna(pl_massj).fillna(pl_bmasse)
    
    if 'pl_rade_imputed' not in data.columns:
        pl_rade = data['pl_rade'] if 'pl_rade' in data.columns else pd.Series(np.nan, index=data.index)
        pl_radj = data['pl_radj'] * 11.2 if 'pl_radj' in data.columns else pd.Series(np.nan, index=data.index)
        data['pl_rade_imputed'] = pl_rade.fillna(pl_radj)

    # B. MISSINGNESS FLAGS (before any median imputation)
    for col in IMPUTATION_FLAG_COLS:
        if col not in data.columns:
            data[col] = np.nan
        data[f'is_imputed_{col}'] = data[col].isna().astype(int)

    if impute_medians is not None:
        for col, med in impute_medians.items():
            if col in data.columns:
                data[col] = data[col].fillna(med)

    # C. ADVANCED PHYSICS (The "Secret Sauce")
    # 1. Density Ratio (Earth = 1.0)
    data['density_ratio'] = data['pl_dens'] / 5.51
    
    # 2. Mass Ratio (Planet Mass / Star Mass)
    data['mass_ratio'] = data['pl_masse_imputed'] / ((data['st_mass'] + 1e-6) * 333000)
    
    # 3. Tidal Lock Proxy (Distance / Star Mass)
    data['tidal_lock_proxy'] = data['pl_ratdor'] / (data['st_mass'] + 1e-6)
    
    # 4. Thermal Contrast
    data['temp_diff_norm'] = (data['st_teff'] - data['pl_eqt']) / data['st_teff']
    
    # 5. Escape Velocity (v = sqrt(M/R))
    data['escape_vel'] = np.sqrt(data['pl_masse_imputed'] / (data['pl_rade_imputed'] + 1e-6))
    
    # 6. Retention Probability (Tanh activation)
    data['retention_prob'] = np.tanh(data['escape_vel'] * 3.0) 
    
    # 7. Stability Score (Gaussian Bell Curves for Temp & Insolation)
    t_score = np.exp(-((data['pl_eqt'] - 288)**2) / (2 * 50**2))
    i_score = np.exp(-((data['pl_insol'] - 1.0)**2) / (2 * 1.5**2))
    data['stability_score'] = (t_score + i_score) / 2

    return data

# ==========================================
# 2. DATA LOADING & TRAINING PREP
# ==========================================
def fetch_and_clean_data():
    """Fetches NASA data and applies the Physics Engine."""
    print("📡 [Data Processor] Fetching NASA Archive Data...")
    cols = [
        'pl_name', 'pl_orbper', 'pl_orbsmax', 'pl_rade', 'pl_radj', 
        'pl_masse', 'pl_massj', 'pl_bmasse', 'pl_dens', 'pl_orbeccen', 
        'pl_insol', 'pl_eqt', 'pl_ratdor', 'pl_ratror', 'st_teff', 
        'st_rad', 'st_mass', 'st_lum', 'sy_pnum'
    ]
    try:
        raw_data = NasaExoplanetArchive.query_criteria(table="pscomppars", select=cols)
        df = raw_data.to_pandas()
    except Exception as e:
        print(f"❌ Error: {e}")
        return pd.DataFrame()

    # Apply the Unified Physics Engine
    df = apply_physics_engine(df)
    
    # Planet Classification (Rocky vs Gas)
    df['planet_type'] = 0
    df.loc[df['pl_rade_imputed'] <= 1.75, 'planet_type'] = 1
    
    return df

def apply_label_logic(df):
    """Applies the deterministic habitability labeling rule."""
    def _label_row(row):
        if row['planet_type'] == 0:
            return 0
        if not (0.35 <= row['pl_insol'] <= 1.7):
            return 0
        if not (180 <= row['pl_eqt'] <= 310):
            return 0
        return 1
    return df.apply(_label_row, axis=1)

def prepare_datasets(df_raw):
    """Prepares untouched Training/Test splits without global SMOTE."""
    df = df_raw.copy()
    df['habitable_candidate'] = apply_label_logic(df)
    
    # STRICT Feature List (Must match exactly during inference)
    features = [
        'pl_orbper', 'pl_orbsmax', 'pl_orbeccen', 'pl_ratdor', 'sy_pnum', 
        'tidal_lock_proxy', 'pl_dens', 'pl_insol', 'pl_eqt', 'pl_ratror', 
        'density_ratio', 'pl_masse_imputed', 'pl_rade_imputed', 'mass_ratio',
        'st_teff', 'st_rad', 'st_mass', 'st_lum', 'temp_diff_norm',
        'escape_vel', 'retention_prob', 'stability_score'
    ]
    
    X = df[features]
    y = df['habitable_candidate']
    
    # Stratified 80/20 split; SMOTE and median imputation are fit on X_train only
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    impute_medians = X_train.median()
    X_train = X_train.fillna(impute_medians)
    X_test = X_test.fillna(impute_medians)
    train_df = df.loc[X_train.index]
    test_df = df.loc[X_test.index]
    
    return {
        "X_train": X_train, "y_train": y_train,
        "X_test": X_test, "y_test": y_test,
        "train_df": train_df, "test_df": test_df,
        "impute_medians": impute_medians,
        "full_df": df,
        "feature_order": features # Export list to ensure order safety
    }