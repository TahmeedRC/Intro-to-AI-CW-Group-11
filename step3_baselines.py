
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from step2_preprocessing import prepare_data, evaluate_model, RANDOM_STATE


# Dataset: UCI Machine Learning Repository (2018).
# Online Shoppers Purchasing Intention Dataset.
# https://doi.org/10.24432/C5F88Q


# Runs three baseline classifiers and compares their performance on the validation set
def run_baselines(filepath="data/online_shoppers_intention.csv", random_state=RANDOM_STATE):

    # 1. Load the preprocessed dataset
    data = prepare_data(filepath, random_state)

    X_train = data["X_train"]
    X_val = data["X_val"]
    y_train = data["y_train"]
    y_val = data["y_val"]

    results = []
    models = {}
    predictions = {}

    print("=" * 60)
    print("BASELINE CLASSIFIER EVALUATION")
    print("=" * 60)

    # 2. Stratified random classifier
    # Predicts TRUE and FALSE based on their proportions in the training data
    random_model = DummyClassifier(
        strategy="stratified",
        random_state=random_state
    )

    random_model.fit(X_train, y_train)

    random_pred = random_model.predict(X_val)
    random_prob = random_model.predict_proba(X_val)[:, 1]

    random_results = evaluate_model(
        "Stratified Random",
        y_val,
        random_pred,
        random_prob
    )

    # Count sessions where an actual purchase was incorrectly predicted as FALSE
    random_fn = ((y_val == 1) & (random_pred == 0)).sum()
    print(f"False Negatives: {random_fn}")

    results.append(random_results)
    models["Stratified Random"] = random_model
    predictions["Stratified Random"] = random_pred

    # 3. Majority class classifier
    # Always predicts the most common class, which is FALSE for this dataset
    majority_model = DummyClassifier(strategy="most_frequent")

    majority_model.fit(X_train, y_train)

    majority_pred = majority_model.predict(X_val)
    majority_prob = majority_model.predict_proba(X_val)[:, 1]

    majority_results = evaluate_model(
        "Majority Classifier",
        y_val,
        majority_pred,
        majority_prob
    )

    # Count sessions where an actual purchase was incorrectly predicted as FALSE
    majority_fn = ((y_val == 1) & (majority_pred == 0)).sum()
    print(f"False Negatives: {majority_fn}")

    results.append(majority_results)
    models["Majority Classifier"] = majority_model
    predictions["Majority Classifier"] = majority_pred

    # 4. Logistic regression baseline
    # Provides a simple machine learning benchmark for comparison with the dummy classifiers
    logistic_model = LogisticRegression(
        max_iter=1000,
        random_state=random_state
    )

    logistic_model.fit(X_train, y_train)

    logistic_pred = logistic_model.predict(X_val)
    logistic_prob = logistic_model.predict_proba(X_val)[:, 1]

    logistic_results = evaluate_model(
        "Logistic Regression",
        y_val,
        logistic_pred,
        logistic_prob
    )

    # Count sessions where an actual purchase was incorrectly predicted as FALSE
    logistic_fn = ((y_val == 1) & (logistic_pred == 0)).sum()
    print(f"False Negatives: {logistic_fn}")

    results.append(logistic_results)
    models["Logistic Regression"] = logistic_model
    predictions["Logistic Regression"] = logistic_pred

    # 5. Compare the results from all three classifiers
    results_df = pd.DataFrame(results)

    print("\n" + "=" * 60)
    print("BASELINE COMPARISON")
    print("=" * 60)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # Return results, trained models and validation predictions for later use
    return {
        "results": results_df,
        "models": models,
        "predictions": predictions
    }


# Only runs when executing this file directly
if __name__ == "__main__":
    run_baselines()

