"""

IN3062: Introduction to Artificial Intelligence - Coursework (Group 11)

"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def run_eda(filepath="data/online_shoppers_intention.csv", output_dir="figures"):
    """
    
    Loads the Online Shoppers Purchasing Intention dataset, prints summary statistics, peforms data quality checks, and saves EDA plots

    """
    
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load dataset
    df = pd.read_csv(filepath)
    print("=" * 60)
    print("1. DATASET OVERVIEW")
    print("=" * 60)
    print(f"Total rows (sessions): {df.shape[0]}")
    print(f"Total columns (17 features + 1 target): {df.shape[1]}\n")

    # 2. Separate features by data type
    continuous_cols = [
        "Administrative", "Administrative_Duration",
        "Informational", "Informational_Duration",
        "ProductRelated", "ProductRelated_Duration",
        "BounceRates", "ExitRates", "PageValues", "SpecialDay"
    ]
    categorical_cols = [
        "Month", "OperatingSystems", "Browser",
        "Region", "TrafficType", "VisitorType", "Weekend"
    ]
    target_col = "Revenue"

    print("Continuous / Numerical Features (10):", continuous_cols)
    print("Categorical / Integer-Coded / Boolean Features (7):", categorical_cols)
    print("Target Variable (1):", target_col, "\n")

    # 3. Data quality checks: missing values and exact duplicates
    print("=" * 60)
    print("2. DATA QUALITY CHECKS")
    print("=" * 60)
    missing_counts = df.isnull().sum()
    print(f"Total missing values across dataset: {missing_counts.sum()}")
    if missing_counts.sum() > 0:
        print(missing_counts[missing_counts > 0])

    duplicate_count = df.duplicated().sum()
    print(f"Exact duplicate rows found: {duplicate_count}\n")

    # 4. Target class distribution (Revenue: TRUE vs FALSE)
    print("=" * 60)
    print("3. TARGET CLASS DISTRIBUTION (Revenue)")
    print("=" * 60)
    class_counts = df[target_col].value_counts()
    class_pcts = df[target_col].value_counts(normalize=True) * 100
    for label in class_counts.index:
        print(f"Revenue = {label}: {class_counts[label]} sessions ({class_pcts[label]:.2f}%)")
    print()

    # 5. Summary statistics and skewness for continuous features
    print("=" * 60)
    print("4. CONTINUOUS FEATURES SUMMARY and SKEWNESS")
    print("=" * 60)
    summary = df[continuous_cols].describe().T[["mean", "std", "min", "50%", "max"]]
    summary["skewness"] = df[continuous_cols].skew()
    print(summary.round(3), "\n")
