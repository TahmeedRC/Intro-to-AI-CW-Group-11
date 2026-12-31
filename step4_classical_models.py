''' IN3062 - Introduction to AI | Group 11
    
Contributors: Dhruv Singh, Neil Sakpal
    
This file trains and compares Decision Tree and Random Forest models
to predict whether an online shopper will make a purchase. It tests different 
model settings and identifies the best-performing model.
'''

import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from step2_preprocessing import prepare_data, evaluate_model, RANDOM_STATE


def train_classical_models(filepath="data/online_shoppers_intention.csv",
                           random_state=RANDOM_STATE, data=None):
    """Train a few simple models and choose the best by validation F1-score."""
                          
    if data is None:
        data = prepare_data(filepath, random_state)

    # Trees do not require standardisation, so am using the unscaled features.
    X_train = data["X_train_raw"]
    X_val = data["X_val_raw"]
    y_train = data["y_train"]
    y_val = data["y_val"]

    # Start with basic models, then test limited tuning and class balancing.
    # class_weight='balanced' gives more importance to the less common TRUE class.
    models_to_try = {
        "Decision Tree (default)": DecisionTreeClassifier(random_state=random_state),
        "Decision Tree (depth 5)": DecisionTreeClassifier(
            max_depth=5, random_state=random_state
        ),
        "Decision Tree (balanced)": DecisionTreeClassifier(
            max_depth=5, class_weight="balanced", random_state=random_state
        ),
        "Random Forest (default)": RandomForestClassifier(
            n_estimators=100, random_state=random_state, n_jobs=-1
        ),
        "Random Forest (depth 10)": RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=random_state, n_jobs=-1
        ),
        "Random Forest (balanced)": RandomForestClassifier(
            n_estimators=100, max_depth=10, class_weight="balanced",
            random_state=random_state, n_jobs=-1
        ),
    }

    results = []
    trained_models = {}
    predictions = {}

    print("=" * 60)
    print("CLASSICAL MODEL COMPARISON - VALIDATION SET")
    print("=" * 60)

    for name, model in models_to_try.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        y_prob = model.predict_proba(X_val)[:, 1]

        # Use the group's shared evaluation function for consistent metrics.
        scores = evaluate_model(name, y_val, y_pred, y_prob)
        results.append(scores)
        trained_models[name] = model
        predictions[name] = y_pred

    # Rank by F1 because purchases (TRUE) are the minority class.
    results_df = pd.DataFrame(results).sort_values(
        by="F1", ascending=False
    ).reset_index(drop=True)

    best_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]

    print("\n" + "=" * 60)
    print("VALIDATION RESULTS (BEST F1 FIRST)")
    print("=" * 60)
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nBest model by validation F1: {best_name}")

    # Show the most influential features of the winning tree-based model.
    importance_df = pd.DataFrame({
        "Feature": data["feature_names"],
        "Importance": best_model.feature_importances_
    }).sort_values("Importance", ascending=False)
    print("\nTop 10 features in the best model:")
    print(importance_df.head(10).to_string(index=False))

    # Create a graph comparing the F1-scores of all six models
    os.makedirs("figures", exist_ok=True)

    plt.figure(figsize=(10, 5))

    plt.barh(results_df["Model"], results_df["F1"], color="maroon")

    plt.xlabel("F1-score")
    plt.ylabel("Model")
    plt.title("Validation F1-score Comparison of Classification Models")

    plt.xlim(0, 1)
    plt.gca().invert_yaxis()

    # Display the F1-score next to each bar
    for i, score in enumerate(results_df["F1"]):
        plt.text(score + 0.01, i, f"{score:.4f}", va="center")

    plt.tight_layout()
    plt.savefig("figures/classical_f1_comparison.png", dpi=300)
    plt.close()

    print("\nF1-score graph saved to figures/classical_f1_comparison.png")

    # Return the trained models and results for use in later steps.
    return {
        "results": results_df,
        "models": trained_models,
        "predictions": predictions,
        "best_model_name": best_name,
        "best_model": best_model,
        "feature_importances": importance_df,
    }

if __name__ == "__main__":
    train_classical_models()
