import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

# Same seed across all scripts so everyone gets identical splits
RANDOM_STATE = 42

def load_and_clean_data(filepath="data/online_shoppers_intention.csv"):
    df = pd.read_csv(filepath)
    initial_rows = len(df)

    # Drop the 125 duplicate rows identified during EDA
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Loaded {initial_rows} rows -> Removed {initial_rows - len(df)} duplicates -> {len(df)} unique sessions.")

    # Convert boolean columns (Weekend and target Revenue) to integers
    df["Weekend"] = df["Weekend"].astype(int)
    df["Revenue"] = df["Revenue"].astype(int)

    return df

def encode_features(df):
    X = df.drop(columns=["Revenue"])
    y = df["Revenue"].values

    # Categorical codes
    categorical_cols = [
        "Month",
        "OperatingSystems",
        "Browser",
        "Region",
        "TrafficType",
        "VisitorType",
    ]

    # Remove one column per category to avoid duplicate info 
    X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True, dtype=int)
    feature_names = list(X_encoded.columns)

    return X_encoded, y, feature_names
