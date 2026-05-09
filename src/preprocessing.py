import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

def preprocess_data(df, test_size=0.2, random_state=42):
    """
    Preprocess the heart disease dataset.
    - Converts target to binary (0: no disease, 1: disease).
    - Imputes missing values.
    - Scales numerical features.
    """
    # 1. Convert target to binary
    # In the raw data, 0 means no disease, 1-4 mean disease
    df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)
    
    X = df.drop('target', axis=1)
    y = df['target']
    
    # 2. Handle missing values
    # We use median for numerical features
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)
    X_imputed = pd.DataFrame(X_imputed, columns=X.columns)
    
    # 3. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # 4. Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame to keep column names
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

if __name__ == "__main__":
    from data_loading import load_data, load_config
    config = load_config()
    df = load_data(config['data']['raw_path'])
    X_train, X_test, y_train, y_test, scaler = preprocess_data(
        df, 
        test_size=config['data']['test_size'], 
        random_state=config['data']['random_state']
    )
    print("Preprocessing complete.")
    print(f"X_train shape: {X_train.shape}")
    print(f"y_train distribution:\n{y_train.value_counts(normalize=True)}")
