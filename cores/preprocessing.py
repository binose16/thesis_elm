import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def load_and_preprocess_data(path, test_size=0.2, val_size=0.1, random_state=42):
    """
    Loads CSV file and returns dict with train/test and scalers.
    Expects a CSV with target column named 'HI' or 'heat_index' or last column target.
    """
    df = pd.read_csv(path)
    # try common column names, otherwise assume last column is target
    if 'HI' in df.columns:
        target_col = 'HI'
    elif 'heat_index' in df.columns:
        target_col = 'heat_index'
    elif 'HeatIndex' in df.columns:
        target_col = 'HeatIndex'
    else:
        target_col = df.columns[-1]

    X = df.drop(columns=[target_col]).values.astype(float)
    y = df[target_col].values.astype(float)

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_scaled = scaler_X.fit_transform(X.reshape(-1, X.shape[1]))
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X_scaled, y_scaled, test_size=test_size, random_state=random_state, shuffle=True
    )

    # optional small validation split taken from train
    if val_size > 0:
        val_fraction = val_size / (1.0 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full, y_train_full, test_size=val_fraction, random_state=random_state, shuffle=True
        )
    else:
        X_train, y_train = X_train_full, y_train_full
        X_val, y_val = X_test, y_test

    X_raw = df.drop(columns=[target_col]).values.astype(float)
    raw_feature_means = X_raw.mean(axis=0)

    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test,
        'y_test': y_test,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'raw_feature_means': raw_feature_means
    }
