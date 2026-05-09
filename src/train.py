import os
import joblib
from data_loading import load_config, load_data
from preprocessing import preprocess_data
from models import get_model, train_model

def run_training_pipeline():
    # 1. Load config
    config = load_config()
    
    # 2. Load data
    print("Loading data...")
    df = load_data(config['data']['raw_path'])
    
    # 3. Preprocess data
    print("Preprocessing data...")
    X_train, X_test, y_train, y_test, scaler = preprocess_data(
        df, 
        test_size=config['data']['test_size'], 
        random_state=config['data']['random_state']
    )
    
    # 4. Initialize model
    print(f"Initializing {config['model']['type']} model...")
    model = get_model(
        model_type=config['model']['type'],
        params=config['model']['params']
    )
    
    # 5. Train model
    print("Training model...")
    model = train_model(model, X_train, y_train)
    
    # 6. Save model and artifacts
    print("Saving artifacts...")
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model.joblib")
    joblib.dump(scaler, "models/scaler.joblib")
    
    # Save test data for evaluation
    os.makedirs("data/processed", exist_ok=True)
    X_test.to_csv("data/processed/X_test.csv", index=False)
    y_test.to_csv("data/processed/y_test.csv", index=False)
    
    print("Training pipeline complete.")
    return model, X_test, y_test

if __name__ == "__main__":
    run_training_pipeline()
