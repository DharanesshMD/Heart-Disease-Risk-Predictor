import shap
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import os
from data_loading import load_config

def explain_model(model_path, X_test_path):
    """Generate SHAP explanations for the model predictions."""
    # 1. Load model and data
    model = joblib.load(model_path)
    X_test = pd.read_csv(X_test_path)
    config = load_config()
    
    # 2. Initialize SHAP Explainer
    # Use TreeExplainer for Random Forest
    explainer = shap.TreeExplainer(model)
    
    # 3. Calculate SHAP values
    num_samples = config['shap'].get('num_samples', 100)
    X_sample = X_test.head(num_samples)
    shap_values = explainer.shap_values(X_sample)
    
    # Handle the case where shap_values is a list (for multiclass or binary with two outputs)
    # RandomForest in sklearn usually returns a list of two arrays for binary classification
    if isinstance(shap_values, list):
        # Index 1 is for the positive class (disease)
        shap_values_to_plot = shap_values[1]
    else:
        shap_values_to_plot = shap_values

    # 4. Generate summary plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values_to_plot, X_sample, show=False)
    
    os.makedirs("reports/figures", exist_ok=True)
    plt.savefig("reports/figures/shap_summary.png", bbox_inches='tight')
    print("SHAP summary plot saved to reports/figures/shap_summary.png")
    
    # 5. Generate waterfall plot for a single instance
    plt.figure(figsize=(10, 6))
    # For waterfall plot, we need to wrap the values in an Explanation object
    # Or just use the newer api if possible
    # In recent SHAP versions, explainer(X) returns an Explanation object
    explanation = explainer(X_sample)
    
    # If binary, index the explanation for the positive class
    if len(explanation.shape) == 3:
        explanation = explanation[:, :, 1]
        
    shap.plots.waterfall(explanation[0], show=False)
    plt.savefig("reports/figures/shap_waterfall_instance_0.png", bbox_inches='tight')
    print("SHAP waterfall plot for first instance saved to reports/figures/shap_waterfall_instance_0.png")

if __name__ == "__main__":
    explain_model(
        "models/model.joblib",
        "data/processed/X_test.csv"
    )
