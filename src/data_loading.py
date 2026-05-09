import pandas as pd
import yaml
import os

def load_config(config_path="config/experiment.yaml"):
    """Load the experiment configuration from a YAML file."""
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def load_data(file_path):
    """Load the heart disease dataset from a CSV file."""
    # Column names for the UCI Heart Disease dataset (Cleveland)
    columns = [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
    ]
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found at {file_path}")
    
    # The dataset uses '?' for missing values
    df = pd.read_csv(file_path, header=None, names=columns, na_values='?')
    return df

if __name__ == "__main__":
    config = load_config()
    raw_data_path = config['data']['raw_path']
    try:
        data = load_data(raw_data_path)
        print(f"Data loaded successfully. Shape: {data.shape}")
        print(data.head())
    except Exception as e:
        print(f"Error loading data: {e}")
