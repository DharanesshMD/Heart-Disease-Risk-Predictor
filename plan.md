Heart Disease Risk Predictor

Predict heart disease risk from patient health measurements and vitals

Tech Stack:
Python, pandas, scikit-learn, SHAP

Handle missing values in clinical data
Train and evaluate a binary classifier
Explain predications using SHAP values

Here is a concrete `plan.md` you can drop into the repo for an agentic IDE to start iterating on.

```markdown
# Heart Disease Risk Predictor – Agentic IDE Plan

Goal: Build an agent-driven workflow that trains a binary classifier to predict heart disease risk from clinical tabular data, handles missing values robustly, and explains individual predictions with SHAP values. [web:2][web:5][web:12]

---

## 1. Project Setup

- Create repo structure:
  - `data/` – raw and processed clinical datasets (e.g., CSV).
  - `notebooks/` – exploratory analysis and prototype models.
  - `src/`
    - `data_loading.py`
    - `preprocessing.py`
    - `models.py`
    - `train.py`
    - `evaluate.py`
    - `explain.py`
  - `config/`
    - `experiment.yaml` – paths, model type, hyperparams, SHAP settings.
  - `tests/` – unit tests for preprocessing and model code.
- Add environment definition:
  - `requirements.txt` or `pyproject.toml` with:
    - `pandas`, `scikit-learn`, `numpy`, `shap`, `matplotlib`/`seaborn`, `jupyter`.
- Agent task: verify environment resolves and install succeeds; run a smoke test script importing all libraries. [web:5][web:12]

---

## 2. Data Ingestion & Schema Detection

- Implement `load_data()` in `data_loading.py`:
  - Read CSV(s) with `pandas.read_csv`.
  - Infer dtypes and basic stats (mean, median, unique counts, missingness per column). [web:13]
- Define configuration for:
  - Target column name (e.g., `heart_disease`).
  - ID column(s) to ignore.
  - Known categorical vs numerical features (or infer via `object` dtype).
- Agent task:
  - Auto-generate a data profile report (missingness table, basic distributions).
  - If target is imbalanced, flag this in logs for later choice of metrics and class weights. [web:2]

---

## 3. Missing Value Handling for Clinical Data

- In `preprocessing.py`, implement a `build_preprocessor()` that returns a `ColumnTransformer` pipeline. [web:2]
  - For numeric features:
    - Strategy: `SimpleImputer(strategy="median")` for robustness to skew.
  - For categorical features:
    - Strategy: `SimpleImputer(strategy="most_frequent")`, then one-hot encode with `OneHotEncoder(handle_unknown="ignore")`.
- Add utility for EDA on missingness:
  - `% missing` per column.
  - Option to drop columns above a configurable missingness threshold (e.g., >40%) with a warning. [web:13]
- Agent tasks:
  - Suggest imputation strategies based on distribution (e.g., median for skewed labs, mean otherwise).
  - Propose dropping or flagging high-missingness features and ask for approval before editing config. [web:7][web:13]

---

## 4. Model Definition (Binary Classifier)

- In `models.py`:
  - Start with a strong baseline for tabular binary classification:
    - `LogisticRegression` with `class_weight="balanced"` for potential label imbalance. [web:2]
  - Optionally support alternative estimators:
    - `RandomForestClassifier`
    - `GradientBoostingClassifier` or `XGBClassifier` (if you add XGBoost later).
- Wrap model and preprocessor into a single `Pipeline`:
  - `Pipeline(steps=[("preprocessor", preprocessor), ("model", clf)])`. [web:2][web:5]
- Agent tasks:
  - Pick default model type based on dataset size and feature count.
  - Generate initial hyperparam grid suggestions tailored to chosen model.

---

## 5. Training, Validation, and Metrics

- Implement `train.py`:
  - Train/validation split with `train_test_split` (e.g., 80/20, stratified by target). [web:2][web:5]
  - Option for cross-validation via `StratifiedKFold`.
- Implement `evaluate.py`:
  - Metrics:
    - ROC AUC, PR AUC (for imbalance).
    - Accuracy, precision, recall, F1.
    - Confusion matrix and threshold-dependent metrics.
- Agent tasks:
  - Run training with default hyperparams and log metrics.
  - If performance is low on recall for the positive class, suggest alternative models or thresholds and re-run. [web:2]

---

## 6. Model Explainability with SHAP

- In `explain.py`, integrate SHAP: [web:6][web:9][web:12]
  - For tree-based models (e.g., RandomForest, GradientBoosting): use `shap.TreeExplainer`.
  - For general models (e.g., LogisticRegression): use `shap.KernelExplainer` on `predict_proba`.
- Implement functions:
  - `compute_global_importance(model, X_sample)`:
    - Produce SHAP values on a representative subset.
    - Generate summary plot of global feature importance (bar or beeswarm).
  - `explain_individual_prediction(model, X_row)`:
    - Return SHAP values and prediction probability for a single patient.
    - Generate force plot or decision plot for that row.
- Agent tasks:
  - Automatically sample a subset of validation data for SHAP to keep runtime manageable.
  - Cache SHAP values on disk for reuse.
  - Surface top positive/negative contributors for each prediction for the IDE UI.

---

## 7. CLI / Agent Entry Points

- Provide simple entry scripts for the agent:
  - `python -m src.train --config config/experiment.yaml`
  - `python -m src.explain --config config/experiment.yaml --patient-id <ID>`
- Each script should:
  - Load config.
  - Load data and model artifacts.
  - Run the appropriate pipeline step (train, evaluate, explain).
- Agent tasks:
  - Orchestrate multi-step runs:
    - `DATA_CHECK → TRAIN → EVAL → EXPLAIN`.
  - On failure (e.g., schema mismatch, missing target), propose and apply code changes with minimal human input.

---

## 8. Testing and Quality Gates

- In `tests/`:
  - Unit tests for:
    - Missing-value handling (no NaNs after preprocessing).
    - Pipeline fit/predict on a tiny synthetic dataset.
    - SHAP explainers run without error on small samples. [web:6][web:13]
- Add basic continuous checks:
  - Linting (e.g., `ruff` or `flake8`).
  - `pytest` on each commit.
- Agent tasks:
  - Auto-generate initial test cases from example runs.
  - Suggest new tests if runtime errors are observed in pipelines.

---

## 9. Future Extensions (Agent Suggestions)

- Hyperparameter search with `RandomizedSearchCV` or `GridSearchCV`.
- Calibration of predicted probabilities (e.g., `CalibratedClassifierCV`) for clinical risk scoring. [web:2]
- Support for model versioning and experiment tracking.
- Simple REST or gRPC endpoint that wraps preprocessing, prediction, and SHAP explanation for live use.

---

## 10. First Agent Milestone

For the initial milestone, the agent should:

1. Load a heart disease CSV dataset and profile missingness and class balance.
2. Train a baseline `LogisticRegression` pipeline with robust imputers.
3. Evaluate on a holdout set with ROC AUC and recall.
4. Produce:
   - A saved model artifact.
   - A global SHAP summary plot.
   - At least one individual-patient explanation artifact.

Once these four steps run end-to-end without manual code edits, the agent can begin iterating on model choice, hyperparameters, and UI wiring.
```

[^1]: https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html

[^2]: https://scikit-learn.org/stable/supervised_learning.html

[^3]: https://www.geeksforgeeks.org/machine-learning/comprehensive-guide-to-classification-models-in-scikit-learn/

[^4]: https://palantir.com/docs/foundry/integrate-models/model-asset-code-repositories-sklearn/

[^5]: https://scikit-learn.org/1.4/tutorial/basic/tutorial.html

[^6]: https://learn-scikit.oneoffcoder.com/shap.html

[^7]: https://www.linkedin.com/pulse/how-handle-missing-data-pandas-like-pro-python-tanu-nanda-prabhu-awirc

[^8]: https://www.kaggle.com/code/satishgunjal/binary-multiclass-classification-using-sklearn

[^9]: https://www.kaggle.com/code/prashant111/explain-your-model-predictions-with-shapley-values

[^10]: https://codesignal.com/learn/courses/data-cleaning-and-preprocessing-techniques/lessons/understanding-and-handling-missing-values-in-datasets-with-python

[^11]: https://www.whizlabs.com/labs/building-a-binary-classification-model-using-scikit-learn

[^12]: https://github.com/shap/shap

[^13]: https://jakevdp.github.io/PythonDataScienceHandbook/03.04-missing-values.html

[^14]: https://github.com/thepycoach/data-science-projects/blob/main/Sklearn Tutorial (Binary Text Classification).ipynb

[^15]: https://shap.readthedocs.io/en/latest/example_notebooks/tabular_examples/model_agnostic/Iris%20classification%20with%20scikit-learn.html

