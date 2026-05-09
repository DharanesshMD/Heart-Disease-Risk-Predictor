import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

def evaluate_model(model_path, X_test_path, y_test_path):
    """Evaluate the trained model and print/save metrics."""
    # 1. Load model and data
    model = joblib.load(model_path)
    X_test = pd.read_csv(X_test_path)
    y_test = pd.read_csv(y_test_path).values.ravel()
    
    # 2. Make predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # 3. Calculate metrics
    report = classification_report(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    
    print("Classification Report:")
    print(report)
    print(f"ROC AUC Score: {auc:.4f}")
    
    # 4. Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    os.makedirs("reports/figures", exist_ok=True)
    plt.savefig("reports/figures/confusion_matrix.png")
    print("Confusion matrix saved to reports/figures/confusion_matrix.png")
    
    # Save metrics to text file
    with open("reports/metrics.txt", "w") as f:
        f.write("Heart Disease Risk Predictor - Evaluation Results\n")
        f.write("==============================================\n\n")
        f.write(f"ROC AUC Score: {auc:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report)

if __name__ == "__main__":
    evaluate_model(
        "models/model.joblib",
        "data/processed/X_test.csv",
        "data/processed/y_test.csv"
    )
