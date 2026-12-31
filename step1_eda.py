''' IN3062 - Introduction to AI | Group 11

Contributor: Mayan Kanji

This file loads the dataset,
performs data quality checks, prints
summary statistics across all 17 features, and saves four
graphs to the 'figures' folder.
'''

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Loads the Online Shoppers Purchasing Intention dataset, prints summary statistics, peforms data quality checks, and saves EDA plots
def run_eda(filepath="data/online_shoppers_intention.csv", output_dir="figures"): 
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
    
    # FIGURE 2: Continuous Features by Purchase Outcome
    key_features = ["PageValues", "ExitRates", "BounceRates", "ProductRelated_Duration"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for idx, col in enumerate(key_features):
        row, col_idx = divmod(idx, 2)
        sns.boxplot(
            data=df,
            x=target_col,
            y=col,
            hue=target_col,
            palette=["#4C72B0", "#DD8452"],
            legend=False,
            ax=axes[row, col_idx],
            showfliers=False  # Hide outliers so interquartile differences are clear
        )
        axes[row, col_idx].set_title(f"{col} by Revenue (Outliers Hidden)", fontsize=11, fontweight="bold")
        axes[row, col_idx].set_xlabel("Purchase Completed (Revenue)")
        axes[row, col_idx].set_ylabel(col)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "eda_continuous_boxplots.png"), dpi=300)
    plt.close()

    # FIGURE 3: Purchases by Month and Visitor Type
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    month_order = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    existing_months = [m for m in month_order if m in df["Month"].unique()]

    sns.countplot(data=df, x="Month", hue=target_col, order=existing_months, palette=["#4C72B0", "#DD8452"], ax=axes[0])
    axes[0].set_title("Sessions & Purchases by Month", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Number of Sessions")
    axes[0].tick_params(axis="x", rotation=45)

    sns.countplot(data=df, x="VisitorType", hue=target_col, palette=["#4C72B0", "#DD8452"], ax=axes[1])
    axes[1].set_title("Sessions & Purchases by Visitor Type", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Visitor Type")
    axes[1].set_ylabel("Number of Sessions")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "eda_categorical_distributions.png"), dpi=300)
    plt.close()

    # FIGURE 4: Correlation Heatmap of Features
    plt.figure(figsize=(10, 8))
    corr_df = df[continuous_cols].copy()
    corr_df["Revenue_Num"] = df[target_col].astype(int)
    corr_matrix = corr_df.corr()

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        linewidths=0.5
    )
    plt.title("Correlation Heatmap of Continuous Features & Revenue", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "eda_correlation_heatmap.png"), dpi=300)
    plt.close()

    print(f"EDA complete. Four figures saved to '{output_dir}' file.")

if __name__ == "__main__":
    run_eda()


