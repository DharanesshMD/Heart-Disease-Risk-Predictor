from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

def get_model(model_type="RandomForest", params=None):
    """
    Model factory function to return a scikit-learn classifier.
    """
    if params is None:
        params = {}
        
    if model_type == "RandomForest":
        return RandomForestClassifier(**params)
    elif model_type == "GradientBoosting":
        return GradientBoostingClassifier(**params)
    elif model_type == "LogisticRegression":
        return LogisticRegression(**params)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

def train_model(model, X_train, y_train):
    """Train the model on the training data."""
    model.fit(X_train, y_train)
    return model
