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

    # 6. Summary of categorical feature cardinalities
    print("=" * 60)
    print("5. CATEGORICAL FEATURE CARDINALITIES")
    print("=" * 60)
    for col in categorical_cols:
        print(f"{col}: {df[col].nunique()} unique values -> {df[col].unique()[:10]}")
    print()

    # Set clean layout for figures
    sns.set_theme(style="whitegrid", font_scale=1.05)

    # FIGURE 1: Target Class Imbalance 
    plt.figure(figsize=(6, 4.5))
    ax = sns.countplot(
        data=df,
        x=target_col,
        hue=target_col,
        palette=["#4C72B0", "#DD8452"],
        legend=False
    )
    plt.title("Target Class Distribution (Online Shopper Revenue)", fontsize=12, fontweight="bold")
    plt.xlabel("Purchase Completed (Revenue)", fontsize=11)
    plt.ylabel("Number of Sessions", fontsize=11)
    for p in ax.patches:
        count = int(p.get_height())
        pct = 100 * count / len(df)
        ax.annotate(
            f"{count:,}\n({pct:.1f}%)",
            (p.get_x() + p.get_width() / 2.0, count),
            ha="center", va="bottom", fontsize=10, fontweight="bold"
        )
    plt.ylim(0, max(class_counts) * 1.15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "eda_class_distribution.png"), dpi=300)
    plt.close()
