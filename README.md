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

## ⚠️ Limitations

- **Rule-Derived Labels (No External Ground Truth):** Training labels (`habitable_candidate`) are generated deterministically by `apply_label_logic` in `data_processor.py` using thresholds on `planet_type` (`pl_rade_imputed <= 1.75`), `pl_insol` (`0.35`–`1.7`), and `pl_eqt` (`180`–`310`). Because there is no independent ground-truth habitability dataset, the ensemble is learning to approximate a known rule rather than discovering validated habitable worlds.
- **Circularity:** Those same label-defining quantities—and physics features derived from them (`temp_diff_norm`, `escape_vel`, `retention_prob`, `stability_score`)—are inputs to the base models. Running `run_ablation_experiment` in `agent_trainer.py` removes these 7 features to measure how much predictive power remains without circularity.
- **External Validation:** To benchmark top-scored planets against independent domain catalogs, compare the model's top-ranked `pl_name` predictions against a published list such as the Planetary Habitability Laboratory (PHL) Habitable Worlds / Habitable Exoplanets Catalog. You will need to source the catalog CSV/table yourself (specifically planet name `pl_name`, conservative vs. optimistic habitable-zone classification, and reference metrics such as Earth Similarity Index).

## 🧩 Missing-Value Handling

- **Training-Set Median Imputation + Missingness Flags:** Missing values are no longer filled with Earth-like defaults or `0`. Instead, `apply_physics_engine` records binary `is_imputed_<col>` indicator flags for missing fields, and `prepare_datasets` imputes missing values using medians fit strictly on `X_train` (applied to `X_train`, `X_test`, and single-planet inference).
- **User-Built Planets:** Any field omitted by the user is flagged as `is_imputed_<col> = 1` and filled with the training-set median.