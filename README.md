# 🪐 Celesto: Exoplanet Habitability Ensemble

A stacked ensemble machine learning model that analyzes exoplanet data from the NASA Exoplanet Archive to determine habitability potential, featuring an optional LLM-generated summary. The stack combines an **Atmosphere Surrogate** (`GradientBoostingRegressor` trained to approximate the analytical heuristic `0.5 * retention_prob + 0.5 * stability_score`), an **Orbit** classifier (`RandomForestClassifier`), and a **Surface** classifier (`CalibratedClassifierCV` + `SVC`), synthesized by a `LogisticRegression` meta-model. Features a Streamlit dashboard for searching real NASA data or designing custom planets.

## 🛠️ Installation

1.  **Create a virtual environment (optional but recommended):**
    ```bash
    python -m venv venv
    # Windows:
    .\venv\Scripts\activate
    # Mac/Linux:
    source venv/bin/activate
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## 🚀 Usage

Run the interactive dashboard:

```bash
streamlit run app.py
```

## ⚖️ Score Calibration

The meta-model outputs a raw habitability probability in `[0, 1]`. For all non-Earth candidates, the final habitability score is scaled by `NON_EARTH_SCORE_CAP = 0.85` (defined in `data_processor.py`) as a deliberate calibration choice to avoid overconfident predictions on unverified exoplanets. The Earth control sample is exempt from this cap so it serves as an unscaled baseline.

## 📊 Evaluation & Ablation Results

Evaluated on **6,488** NASA Exoplanet Archive planets (**32** positives, **0.493%** prevalence) using **5×2 repeated stratified cross-validation**, with median imputation, SMOTE, base models, and out-of-fold meta-model stacking fit strictly inside each training fold:

| Model | Precision | Recall | F1 | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Prevalence Baseline** | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.005 ± 0.000` |
| **Logistic Regression (all 22)** | `0.278 ± 0.045` | `0.950 ± 0.150` | `0.430 ± 0.067` | `0.663 ± 0.147` |
| **Single RF (all 22)** | `1.000 ± 0.000` | `0.902 ± 0.152` | `0.941 ± 0.099` | `0.953 ± 0.100` |
| **Stacked Ensemble (all 22)** | `0.139 ± 0.034` | `0.936 ± 0.151` | `0.241 ± 0.051` | `0.755 ± 0.189` |
| **Single RF (Tier 1: -7 circular)** | `0.195 ± 0.067` | `0.757 ± 0.241` | `0.309 ± 0.101` | `0.444 ± 0.170` |
| **Stacked Ensemble (Tier 1)** | `0.086 ± 0.021` | `0.919 ± 0.153` | `0.157 ± 0.037` | `0.413 ± 0.167` |
| **Single RF (Tier 2: -10)** | `0.201 ± 0.049` | `0.774 ± 0.203` | `0.317 ± 0.075` | `0.424 ± 0.166` |
| **Stacked Ensemble (Tier 2)** | `0.088 ± 0.021` | `0.919 ± 0.153` | `0.160 ± 0.037` | `0.395 ± 0.166` |
| **Single RF (Tier 3: -16)** | `0.094 ± 0.041` | `0.505 ± 0.205` | `0.157 ± 0.068` | `0.263 ± 0.086` |
| **Stacked Ensemble (Tier 3)** | `0.078 ± 0.017` | `0.890 ± 0.161` | `0.144 ± 0.031` | `0.229 ± 0.149` |

- **Uncapped OOF Brier Score:** `0.0238 ± 0.0045` (calibration bins show overconfidence at high predicted probabilities).
- **Key Takeaway:** A single Random Forest on all 22 features outperforms the stacked ensemble (`PR-AUC 0.953` vs `0.755`) because it can directly learn the 3-feature threshold rule; removing circular features in Tiers 1–3 drops PR-AUC sharply across both architectures.

## ⚠️ Limitations

- **Rule-Derived Labels (No External Ground Truth):** Training labels (`habitable_candidate`) are generated deterministically by `apply_label_logic` in `data_processor.py` using thresholds on `planet_type` (`pl_rade_imputed <= 1.75`), `pl_insol` (`0.35`–`1.7`), and `pl_eqt` (`180`–`310`). Because there is no independent ground-truth habitability dataset, the ensemble is learning to approximate a known rule rather than discovering validated habitable worlds.
- **Circularity:** Those same label-defining quantities—and physics features derived from them (`temp_diff_norm`, `escape_vel`, `retention_prob`, `stability_score`)—are inputs to the base models. Running `run_ablation_experiment` in `agent_trainer.py` removes these 7 features to measure how much predictive power remains without circularity.
- **External Validation:** To benchmark top-scored planets against independent domain catalogs, compare the model's top-ranked `pl_name` predictions against a published list such as the Planetary Habitability Laboratory (PHL) Habitable Worlds / Habitable Exoplanets Catalog. You will need to source the catalog CSV/table yourself (specifically planet name `pl_name`, conservative vs. optimistic habitable-zone classification, and reference metrics such as Earth Similarity Index).

## 🧩 Missing-Value Handling

- **Training-Set Median Imputation + Missingness Flags:** Missing values are no longer filled with Earth-like defaults or `0`. Instead, `apply_physics_engine` records binary `is_imputed_<col>` indicator flags for missing fields, and `prepare_datasets` imputes missing values using medians fit strictly on `X_train` (applied to `X_train`, `X_test`, and single-planet inference).
- **User-Built Planets:** Any field omitted by the user is flagged as `is_imputed_<col> = 1` and filled with the training-set median.