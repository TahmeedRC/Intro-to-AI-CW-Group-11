"""IN3062 Group 11 - Classical machine learning models.

Checks whether our selected classical classifiers remain reliable when:
1. The train/validation split is changed (different random seeds).
2. We train with slightly less data.
3. Small amounts of noise are added to validation browsing features.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from step2_preprocessing import prepare_data, evaluate_model, RANDOM_STATE


# Configurations selected from Step 4 validation experiments.
# Keep them fixed during robustness checks: do not retune on each validation set.
def create_models(seed):
    return {
        "Decision Tree (depth 5)": DecisionTreeClassifier(
            max_depth=5, random_state=seed
        ),
        "Random Forest (balanced)": RandomForestClassifier(
            n_estimators=100, max_depth=10,
            class_weight="balanced", random_state=seed, n_jobs=-1
        ),
    }


def score_model(name, model, X_val, y_val):
    """Evaluate one trained model using the group's shared metrics."""
    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]
    return evaluate_model(name, y_val, predictions, probabilities,
                          print_report=False)


def run_final_evaluation(filepath="data/online_shoppers_intention.csv",
                         output_dir="figures", random_state=RANDOM_STATE):
    """Run Step 7 checks and save CSV tables for the group report.

    Despite the filename, the final holdout TEST evaluation belongs to Step 8.
    """
    os.makedirs(output_dir, exist_ok=True)
    rows = []

    # CHECK 1: Repeat training with three different stratified splits.
    # The same model configurations are used for every seed.
    print("\n1. CHECKING DIFFERENT RANDOM SEEDS")
    for seed in [random_state, 21, 123]:
        data = prepare_data(filepath, random_state=seed)
        for name, model in create_models(seed).items():
            model.fit(data["X_train_raw"], data["y_train"])
            result = score_model(name, model, data["X_val_raw"], data["y_val"])
            rows.append({"Check": "Different seeds", "Setting": str(seed), **result})
            print(f"Seed {seed} | {name} | F1: {result['F1']:.4f}")

    # Use the original split for the remaining two checks, so that only
    # the amount of training data or the validation noise changes.
    data = prepare_data(filepath, random_state=random_state)
    X_train = data["X_train_raw"]
    X_val = data["X_val_raw"]
    y_train = data["y_train"]
    y_val = data["y_val"]

    # CHECK 2: Train on 100%, 90%, and 80% of the training data.
    # Stratification preserves approximately the same purchase proportion.
    print("\n2. CHECKING SMALLER TRAINING SETS")
    for fraction in [1.0, 0.9, 0.8]:
        if fraction == 1.0:
            X_subset, y_subset = X_train, y_train
        else:
            X_subset, _, y_subset, _ = train_test_split(
                X_train, y_train, train_size=fraction,
                stratify=y_train, random_state=random_state
            )

        for name, model in create_models(random_state).items():
            model.fit(X_subset, y_subset)
            result = score_model(name, model, X_val, y_val)
            rows.append({"Check": "Training size", "Setting": f"{fraction:.0%}", **result})
            print(f"Training {fraction:.0%} | {name} | F1: {result['F1']:.4f}")

    # CHECK 3: Add small Gaussian noise to three continuous validation columns.
    # Noise is relative to the *training* standard deviation of each feature.
    # The trained models and labels stay unchanged.
    print("\n3. CHECKING SENSITIVITY TO SMALL INPUT NOISE")
    noisy_features = ["BounceRates", "ExitRates", "ProductRelated_Duration"]
    feature_indices = [data["feature_names"].index(col) for col in noisy_features]
    feature_stds = X_train[:, feature_indices].std(axis=0)
    rng = np.random.default_rng(random_state)
    trained_models = create_models(random_state)
    for model in trained_models.values():
        model.fit(X_train, y_train)

    for noise_level in [0.0, 0.02, 0.05]:
        X_noisy = X_val.copy()
        if noise_level > 0:
            noise = rng.normal(
                loc=0.0, scale=noise_level * feature_stds,
                size=(len(X_noisy), len(feature_indices))
            )
            X_noisy[:, feature_indices] = np.maximum(
                0, X_noisy[:, feature_indices] + noise
            )

        for name, model in trained_models.items():
            result = score_model(name, model, X_noisy, y_val)
            rows.append({"Check": "Validation noise", "Setting": f"{noise_level:.0%}", **result})
            print(f"Noise {noise_level:.0%} | {name} | F1: {result['F1']:.4f}")

    # Save full results and summarise variation across seeds.
    results = pd.DataFrame(rows)
    results_path = os.path.join(output_dir, "robustness_results.csv")
    results.to_csv(results_path, index=False)

    seed_results = results[results["Check"] == "Different seeds"]
    summary = seed_results.groupby("Model")[["F1", "Precision", "Recall"]].agg(["mean", "std"]).round(4)
    summary_path = os.path.join(output_dir, "robustness_seed_summary.csv")
    summary.to_csv(summary_path)

    print("\n" + "=" * 60)
    print("ROBUSTNESS SUMMARY ACROSS RANDOM SEEDS")
    print("=" * 60)
    print(summary.to_string())
    print(f"\nSaved full results to {results_path}")
    print(f"Saved seed summary to {summary_path}")
    print("Final holdout test set was NOT evaluated.")

    # Return the data for later plots and report writing.
    return {"results": results, "seed_summary": summary}


if __name__ == "__main__":
    run_final_evaluation()

