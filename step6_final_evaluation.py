'''IN3062 - Introduction to AI | Group 11

Contributors: Dhruv Singh, Tahmeed Chowdhury, Mayan Kanji

This file tests how reliable our machine learning models are
when using different training data, random seeds and noisy inputs.
It compares their performance and saves the results for our report.
'''

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Perceptron
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

from step2_preprocessing import prepare_data, evaluate_model, RANDOM_STATE

from step5_neural_network import build_mlp

# Configurations selected from Step 4 validation experiments.
# Keep them fixed during robustness checks: do not retune on each validation set.
def create_models(seed, input_dim):
    """Create models using the selected hyperparameters."""

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)

    return {
        "Decision Tree (depth 5)": DecisionTreeClassifier(
            max_depth=5, random_state=seed
        ),
        "Random Forest (balanced)": RandomForestClassifier(
            n_estimators=100, max_depth=10,
            class_weight="balanced", random_state=seed, n_jobs=-1
        ),
        "MLP (Larger)": build_mlp(
            input_dim=input_dim,
            hidden_layers=(128, 64),
            dropout_rate=0.0,
            learning_rate=0.001
        ),
        "Perceptron (L2)": Perceptron(
            max_iter=40,
            tol=0.001,
            eta0=1,
            class_weight="balanced",
            penalty="l2",
            alpha=0.0001,
            random_state=seed
        )
    }

def train_models(X_train, y_train, X_val, y_val, seed):
    """Train all four models using the appropriate preprocessing."""

    # Fit scaling on the current training data only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    models = create_models(seed, X_train.shape[1])

    # Calculate balanced class weights
    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    class_weights = {
        int(label): float(weight)
        for label, weight in zip(classes, weights)
    }

    for name, model in models.items():

        if name == "MLP (Larger)":
            early_stopping = keras.callbacks.EarlyStopping(
                monitor="val_loss",
                min_delta=0.001,
                patience=5,
                restore_best_weights=True
            )

            model.fit(
                X_train_scaled,
                y_train,
                validation_data=(X_val_scaled, y_val),
                epochs=20,
                batch_size=32,
                callbacks=[early_stopping],
                class_weight=class_weights,
                verbose=0
            )

        elif name == "Perceptron (L2)":

            model.fit(X_train_scaled, y_train)

        else:

            # Tree-based models use unscaled features
            model.fit(X_train, y_train)

    return models, scaler


def score_model(name, model, X_val, y_val, scaler):
    """Evaluate models using the group's shared metrics."""

    if isinstance(model, keras.Model):

        X_scaled = scaler.transform(X_val)

        probabilities = model.predict(
            X_scaled, verbose=0
        ).ravel()

        predictions = (probabilities >= 0.5).astype(int)

    elif isinstance(model, Perceptron):

        X_scaled = scaler.transform(X_val)

        predictions = model.predict(X_scaled)
        probabilities = model.decision_function(X_scaled)

    else:

        predictions = model.predict(X_val)
        probabilities = model.predict_proba(X_val)[:, 1]

    return evaluate_model(
        name,
        y_val,
        predictions,
        probabilities,
        print_report=False
    )


def run_final_evaluation(filepath="data/online_shoppers_intention.csv",
                         output_dir="figures", random_state=RANDOM_STATE):

    """Run robustness checks and evaluate final models on the holdout test set."""


    os.makedirs(output_dir, exist_ok=True)

    rows = []

    data = prepare_data(filepath, random_state)
    X_train = data["X_train_raw"]
    X_val = data["X_val_raw"]
    y_train = data["y_train"]
    y_val = data["y_val"]

    # Combine only training and validation data for alternative splits.
    # This keeps the original holdout test set seperate.
    X_dev = np.vstack((X_train, X_val))
    y_dev = np.concatenate((y_train, y_val))

    # CHECK 1: Different random seeds
    print("\n1. CHECKING DIFFERENT RANDOM SEEDS")
    for seed in [random_state, 21, 123]:

        if seed == random_state:

            X_seed_train = X_train
            X_seed_val = X_val
            y_seed_train = y_train
            y_seed_val = y_val

        else:

            (
                X_seed_train,
                X_seed_val,
                y_seed_train,
                y_seed_val
            ) = train_test_split(
                X_dev,
                y_dev,
                test_size=len(y_val),
                stratify=y_dev,
                random_state=seed
            )

        models, scaler = train_models(
            X_seed_train,
            y_seed_train,
            X_seed_val,
            y_seed_val,
            seed
        )

        for name, model in models.items():

            result = score_model(
                name,
                model,
                X_seed_val,
                y_seed_val,
                scaler
            )

            rows.append({
                "Check": "Different seeds",
                "Setting": str(seed),
                **result
            })

            print(
                f"Seed {seed} | {name} | "
                f"F1: {result['F1']:.4f}"
            )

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

        models,scaler = train_models(
            X_subset,
            y_subset,
            X_val,
            y_val,
            random_state
        )

        for name, model in models.items():

            result = score_model(
                name,
                model,
                X_val,
                y_val,
                scaler
            )

            rows.append({
                "Check": "Training size",
                "Setting": f"{fraction:.0%}",
                **result
            })

            print(
                f"Training {fraction:.0%} | {name} | "
                f"F1: {result['F1']:.4f}"
            )

    # CHECK 3: Add small Gaussian noise to three continuous validation columns.
    # Noise is relative to the *training* standard deviation of each feature.
    # The trained models and labels stay unchanged.
    print("\n3. CHECKING SENSITIVITY TO SMALL INPUT NOISE")
    noisy_features = ["BounceRates", "ExitRates", "ProductRelated_Duration"]
    feature_indices = [data["feature_names"].index(col) for col in noisy_features]
    feature_stds = X_train[:, feature_indices].std(axis=0)
    rng = np.random.default_rng(random_state)
    models, scaler = train_models(
        X_train,
        y_train,
        X_val,
        y_val,
        random_state
    )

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

        for name, model in models.items():
            result = score_model(name, model, X_noisy, y_val, scaler)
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
    print(f"Total robustness evaluations: {len(results)}")
    
    # CHECK 4: Final holdout test evaluation 
    # Reuses 'models' and 'scaler' trained on 100% of X_train with random_state
    print("\n" + "=" * 60)
    print("FINAL HOLDOUT TEST SET EVALUATION")
    print("=" * 60)

    X_test = data["X_test_raw"]
    y_test = data["y_test"]

    test_rows = []
    for name, model in models.items():
        test_result = score_model(name, model, X_test, y_test, scaler)
        test_rows.append(test_result)

    test_results_df = pd.DataFrame(test_rows).sort_values(
        by="F1", ascending=False
    ).reset_index(drop=True)

    test_path = os.path.join(output_dir, "final_test_results.csv")
    test_results_df.to_csv(test_path, index=False)

    print(test_results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Saved final holdout test results to {test_path}")

    # Return the data for later plots and report writing.
    return {
        "results": results,
        "seed_summary": summary,
        "test_results": test_results_df,
    }

if __name__ == "__main__":
    run_final_evaluation()
