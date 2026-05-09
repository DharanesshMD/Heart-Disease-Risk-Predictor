# Project Lessons

## Environment Setup
- **PEP 668**: Python environments on macOS are often externally managed. Always use a virtual environment (`python3 -m venv venv`) to avoid "externally-managed-environment" errors.
- **PYTHONPATH**: When running scripts from `src/` that import other modules in the same directory, ensure `src/` is in the `PYTHONPATH` or run from the root with proper path handling.

## Data Processing
- **Missing Values**: The UCI Heart Disease dataset uses '?' as a placeholder for missing values. Use `na_values='?'` in `pd.read_csv`.
- **Target Encoding**: The raw dataset has multi-class labels (0-4). For binary classification, map any value > 0 to 1.

## Modeling & Explainability
- **SHAP values**: For `RandomForestClassifier` in scikit-learn, `TreeExplainer.shap_values` returns a list of two arrays (one for each class). Use the second array (index 1) for heart disease risk (positive class).
- **Explanation Objects**: Recent versions of SHAP prefer using the `explainer(X)` syntax which returns an `Explanation` object, making waterfall plots easier to generate.
