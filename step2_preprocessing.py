''' IN3062 - Introduction to AI | Group 11

Contributors: Mayan Kanji, Neil Sakpal

This file cleans the dataset by removing duplicates, encodes categorical
features into binary columns, creates test splits with leakage-free scaling,
and uses a shared evaluation function.
'''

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
    
def prepare_data(filepath="data/online_shoppers_intention.csv", random_state=RANDOM_STATE):
    df = load_and_clean_data(filepath)
    X_encoded, y, feature_names = encode_features(df)

    # Split 70% train and 30% temp 
    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        X_encoded,
        y,
        test_size=0.30,
        stratify=y,
        random_state=random_state,
    )

    # Split the remaining 30% into 15% validation and 15% test
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_state,
    )

    # Fit StandardScaler only on training features, so validation/test statistics don't leak into training
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    # Return scaled and unscaled versions 
    return {
        "X_train": X_train_scaled,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,
        "X_train_raw": X_train_raw.values,
        "X_val_raw": X_val_raw.values,
        "X_test_raw": X_test_raw.values,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "feature_names": feature_names,
        "scaler": scaler,
    }

def evaluate_model(model_name, y_true, y_pred, y_prob=None, print_report=True):
    # Shared helper so all group members evaluate models with the same metrics
    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, y_prob) if y_prob is not None else np.nan,
    }

    if print_report:
        cm = confusion_matrix(y_true, y_pred)
        print(f"\n--- {model_name} Evaluation ---")
        print(
            f"Accuracy: {metrics['Accuracy']:.4f} | "
            f"Precision: {metrics['Precision']:.4f} | "
            f"Recall: {metrics['Recall']:.4f} | "
            f"F1: {metrics['F1']:.4f} | "
            f"ROC-AUC: {metrics['ROC_AUC']:.4f}"
        )
        print(f"Confusion Matrix:\n{cm}")

    return metrics

# Only runs when executing this file directly
if __name__ == "__main__":
    data = prepare_data()
    print("\n" + "=" * 60)
    print("PREPROCESSING SUMMARY")
    print("=" * 60)
    print(f"Total encoded features: {len(data['feature_names'])}")
    print(f"Train shape: {data['X_train'].shape} | Positive class: {data['y_train'].mean():.2%}")
    print(f"Val shape:   {data['X_val'].shape} | Positive class: {data['y_val'].mean():.2%}")
    print(f"Test shape:  {data['X_test'].shape} | Positive class: {data['y_test'].mean():.2%}")



