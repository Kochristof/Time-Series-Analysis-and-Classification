
# Report — Time-series Classification (Process Active vs Inactive)
**Author:** Konstantinos Christoforidis  
**Date:** 2026-02-08

## 1. Objective
Build a classification model to predict **process active (1)** vs **inactive/other (0)** from time-series sensor data; produce EDA, engineered features, a trained model, and a deployable inference pipeline (pickle/ONNX acceptable).

## 2. Dataset & Signals
Columns include `datetime`, `provider`, `value` (°C), `start_value` (binary), `level (mm)`, `frequency (%)`, `status` (valve), `speed (RPM)`, and label `process` (0/1). See assignment brief for details.

## 3. Method
- **EDA**: class balance; temperature trend over time.
- **Feature engineering (per provider)**: lags (1–3), first differences, rolling mean/std (windows 3/5/15), time encodings (`sin_t`, `cos_t` of minute-of-day).
- **Model**: `RandomForestClassifier(n_estimators=300, class_weight='balanced')` inside a pipeline with `StandardScaler`.
- **Validation**: `TimeSeriesSplit (k=5)` to respect chronology and avoid look‑ahead.

## 4. Results
- Cross‑validation metrics by fold: **cv_results.csv** (attached).  
- Final fold detailed report and **ROC AUC**: **evaluation.txt** (attached).  
- Confusion matrix (final fold): **confusion_matrix.png** (attached).  

> Note: The notebook saves these artifacts when run; artifact links may also be provided from previous runs.

## 5. Deployment
- Saved pipeline (preprocessing + model): **model_rf_timeseries.pkl**. Load with `joblib.load(...)` and call `predict_proba`/`predict` on features produced by the same inference function (included in the notebook).

## 6. Next Steps (optional enhancements)
- Frequency‑domain features (FFT energy, bandpower).  
- Grouped CV by `provider` to test cross‑setup generalization.  
- Hyperparameter tuning (GridSearchCV / Optuna).  
- Interpretability via permutation importance / SHAP.  
- Export to ONNX for wider runtime support.

## 7. Reproducibility
Run `assignment_timeseries.ipynb` top‑to‑bottom with `test_dataframe.csv` in the same folder. The notebook will regenerate metrics, plots, and `model_rf_timeseries.pkl`.
