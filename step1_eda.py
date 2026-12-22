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
