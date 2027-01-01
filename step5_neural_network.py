import numpy as np
import pandas as pd
import tensorflow as tf
import os
import matplotlib.pyplot as plt 
import joblib 

from sklearn.metrics import ConfusionMatrixDisplay

from tensorflow import keras
from tensorflow.keras import layers
from sklearn.utils.class_weight import compute_class_weight

from sklearn.linear_model import Perceptron

from step2_preprocessing import prepare_data, evaluate_model, RANDOM_STATE


def build_mlp(input_dim, hidden_layers, dropout_rate, learning_rate):
    """Build and compile a configurable multilayer perceptron."""

    model = keras.Sequential()

    # Input layer
    model.add(keras.Input(shape=(input_dim,)))

    # Add the specified hidden layers
    for neurons in hidden_layers:
        model.add(layers.Dense(neurons, activation="relu"))

        # Add dropout if enabled
        if dropout_rate > 0:
            model.add(layers.Dropout(dropout_rate))

    # Binary classification output layer
    model.add(layers.Dense(1, activation="sigmoid"))

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


def train_neural_network(
    filepath="data/online_shoppers_intention.csv",
    random_state=RANDOM_STATE,
    data=None
):
    """Train and compare multiple neural network configurations."""

    # Load the group's preprocessed dataset
    if data is None:
        data = prepare_data(filepath, random_state)

    X_train = data["X_train"]
    X_val = data["X_val"]
    y_train = data["y_train"]
    y_val = data["y_val"]

    # Calculate balanced class weights from training labels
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

    print("Class weights:", class_weights)

    # Experimental configurations:
    # Name, hidden layers, dropout, learning rate,
    # class weighting, early stopping

    configurations = [
        ("MLP (Initial)", (64, 32), 0.0, 0.001, False, False),
        ("MLP (Early Stopping)", (64, 32), 0.0, 0.001, False, True),
        ("MLP (Weighted)", (64, 32), 0.0, 0.001, True, True),
        ("MLP (Dropout 20%)", (64, 32), 0.2, 0.001, True, True),
        ("MLP (Dropout 10%)", (64, 32), 0.1, 0.001, True, True),
        ("MLP (Dropout 40%)", (64, 32), 0.4, 0.001, True, True),
        ("MLP (Smaller)", (32,), 0.0, 0.001, True, True),
        ("MLP (Larger)", (128, 64), 0.0, 0.001, True, True),
        ("MLP (Lower LR)", (64, 32), 0.0, 0.0001, True, True),
        ("MLP (Higher LR)", (64, 32), 0.0, 0.01, True, True)
    ]

    results = []
    trained_models = {}
    predictions = {}
    histories = {}

    # Train and evaluate each configuration
    for configuration in configurations:

        name, hidden_layers, dropout_rate, learning_rate, weighted, use_early_stopping = configuration

        print("\n" + "=" * 60)
        print("Training:", name)
        print("=" * 60)

        # Reset Keras state and random seed for each experiment
        keras.backend.clear_session()
        tf.keras.utils.set_random_seed(random_state)

        # Build a fresh neural network
        model = build_mlp(
            input_dim=X_train.shape[1],
            hidden_layers=hidden_layers,
            dropout_rate=dropout_rate,
            learning_rate=learning_rate
        )

        # Configure early stopping when required
        callbacks = []

        if use_early_stopping:
            early_stopping = keras.callbacks.EarlyStopping(
                monitor="val_loss",
                min_delta=0.001,
                patience=5,
                restore_best_weights=True,
                verbose=1
            )

            callbacks.append(early_stopping)

        # Enable class weighting when required
        current_weights = class_weights if weighted else None

        # Train the current model
        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=20,
            batch_size=32,
            callbacks=callbacks,
            class_weight=current_weights,
            verbose=1
        )

        # Generate validation predictions
        y_prob = model.predict(X_val, verbose=0).ravel()
        y_pred = (y_prob >= 0.5).astype(int)

        # Evaluate the model using the group's shared function
        scores = evaluate_model(
            name,
            y_val,
            y_pred,
            y_prob
        )

        # Record hyperparameters alongside evaluation results
        scores["Hidden Layers"] = str(hidden_layers)
        scores["Dropout"] = dropout_rate
        scores["Learning Rate"] = learning_rate
        scores["Class Weighted"] = weighted
        scores["Early Stopping"] = use_early_stopping
        scores["Epochs"] = len(history.history["loss"])

        results.append(scores)

        trained_models[name] = model
        predictions[name] = y_pred
        histories[name] = history.history

    # Rank all configurations by validation F1-score
    results_df = pd.DataFrame(results).sort_values(
        by="F1",
        ascending=False
    ).reset_index(drop=True)

    best_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]

    # Display the final comparison
    print("\n" + "=" * 60)
    print("NEURAL NETWORK HYPERPARAMETER COMPARISON")
    print("=" * 60)

    print(results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    ))

    print(f"\nBest model by validation F1: {best_name}")
    print(f"Best F1-score: {results_df.iloc[0]['F1']:.4f}")

    return {
        "results": results_df,
        "models": trained_models,
        "predictions": predictions,
        "histories": histories,
        "best_model_name": best_name,
        "best_model": best_model
    }

def train_perceptron(
        filepath="data/online_shoppers_intention.csv",
        random_state=RANDOM_STATE,
        data=None
):
    """Train and compare multiple Perceptron configurations."""

    # Load the group's preprocessed dataset
    if data is None:
        data = prepare_data(filepath, random_state)

    X_train = data["X_train"]    
    X_val = data["X_val"]
    y_train = data["y_train"]
    y_val = data["y_val"]

    # Initial configuration is based on the first lecture
    # Subsequent configurations investigate class balancing,
    # maximum training iterations and L2 regularisation

    models_to_try = {
        "Perceptron (Initial)": Perceptron(
            max_iter=40,
            tol=0.001,
            eta0=1,
            random_state=random_state
        ),

        "Perceptron (Balanced)": Perceptron(
            max_iter=40,
            tol=0.001,
            eta0=1,
            class_weight="balanced",
            random_state=random_state
        ),

        "Perceptron (More Iterations)": Perceptron(
            max_iter=1000,
            tol=0.001,
            eta0=1,
            class_weight="balanced",
            random_state=random_state
        ),

        "Perceptron (L2)": Perceptron(
            max_iter=40,
            tol=0.001,
            eta0=1,
            class_weight="balanced",
            penalty="l2",
            alpha=0.0001,
            random_state=random_state
        ),

        "Perceptron (Stronger L2)": Perceptron(
            max_iter=40,
            tol=0.001,
            eta0=1,
            class_weight="balanced",
            penalty="l2",
            alpha=0.001,
            random_state=random_state
        )

    }

    results = []
    trained_models = {}
    predictions = {}

    # Train and evaluate each Perceptron configuration
    for name, model in models_to_try.items():

        print("\n" + "=" * 60)
        print("Training:", name)
        print("=" * 60)

        # Train the model
        model.fit(X_train, y_train)

        # Generate validation predictions
        y_pred = model.predict(X_val)

        # Use decision scores for ROC-AUC
        # since Perceptron does not support predict_proba()
        y_scores = model.decision_function(X_val)

        # Evaluate using the group's shared evaluation function
        scores = evaluate_model(
            name,
            y_val,
            y_pred,
            y_scores
        )

        # Record model hyperparameters and training iterations
        scores["Max Iterations"] = model.max_iter
        scores["Iterations Completed"] = model.n_iter_
        scores["Learning Rate"] = model.eta0
        scores["Class Weighted"] = model.class_weight == "balanced"
        scores["Penalty"] = str(model.penalty)
        scores["Alpha"] = model.alpha if model.penalty else None

        results.append(scores)
        trained_models[name] = model
        predictions[name] = y_pred

    # Rank configurations by validation F1-score
    results_df = pd.DataFrame(results).sort_values(
        by="F1",
        ascending=False
    ).reset_index(drop=True)

    best_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]

    print("\n" + "=" * 60)
    print("PERCEPTRON HYPERPARAMETER COMPARISON")
    print("=" * 60)

    print(results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    ))

    print(f"\nBest Perceptron: {best_name}")
    print(f"Best F1-score: {results_df.iloc[0]['F1']:.4f}")

    return {
        "results": results_df,
        "models": trained_models,
        "predictions": predictions,
        "best_model_name": best_name,
        "best_model": best_model
    }

def export_results(mlp_results, perceptron_results, data, 
                   output_dir="figures"):
    """Export validation results and generate comparison figures."""

    # Create the output directory if it does not exist
    os.makedirs(output_dir, exist_ok=True)

    # Save individual hyperparameter comparison tables
    mlp_results["results"].to_csv(
        os.path.join(output_dir, "mlp_results.csv"),
        index=False
    )

    perceptron_results["results"].to_csv(
        os.path.join(output_dir, "perceptron_results.csv"),
        index=False
    )

    # Compare the best model from each family
    metric_columns = [
        "Model", "Accuracy", "Precision",
        "Recall", "F1", "ROC_AUC"
    ]

    comparison = pd.concat([
        mlp_results["results"].iloc[[0]][metric_columns],
        perceptron_results["results"].iloc[[0]][metric_columns]
    ], ignore_index=True)

    comparison.to_csv(
        os.path.join(output_dir, "neural_models_comparison.csv"),
        index=False
    )

    print("\n" + "=" * 60)
    print("BEST MLP VS BEST PERCEPTRON")
    print("=" * 60)

    print(comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    ))

    # Figure 1: MLP hyperparameter comparison
    mlp_table = mlp_results["results"]

    plt.figure(figsize=(10, 6))
    plt.barh(mlp_table["Model"], mlp_table["F1"],
             color="steelblue")

    plt.gca().invert_yaxis()
    plt.xlabel("Validation F1-score")
    plt.ylabel("Model configuration")
    plt.title("MLP Hyperparameter Comparison")
    plt.xlim(0, 1)
    plt.tight_layout()

    plt.savefig(
        os.path.join(output_dir, "mlp_hyperparameter_comparison.png"),
        dpi=300
    )
    plt.close()

    # Figure 2: Perceptron hyperparameter comparison
    perceptron_table = perceptron_results["results"]

    plt.figure(figsize=(10, 5))
    plt.barh(perceptron_table["Model"],
             perceptron_table["F1"], color="darkorange")

    plt.gca().invert_yaxis()
    plt.xlabel("Validation F1-score")
    plt.ylabel("Model configuration")
    plt.title("Perceptron Hyperparameter Comparison")
    plt.xlim(0, 1)
    plt.tight_layout()

    plt.savefig(
        os.path.join(output_dir, "perceptron_hyperparameter_comparison.png"),
        dpi=300
    )
    plt.close()

    # Figure 3: Training and validation loss of the best MLP
    best_mlp_name = mlp_results["best_model_name"]
    history = mlp_results["histories"][best_mlp_name]

    epochs = range(1, len(history["loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["loss"], label="Training loss")
    plt.plot(epochs, history["val_loss"], label="Validation loss")

    plt.xlabel("Epoch")
    plt.ylabel("Binary cross-entropy loss")
    plt.title(f"Training and Validation Loss: {best_mlp_name}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(output_dir, "best_mlp_loss_curve.png"),
        dpi=300
    )
    plt.close()

    # Figure 4: Comparison of the best MLP and Perceptron
    comparison.set_index("Model").plot(
        kind="bar",
        figsize=(10, 6),
        rot=0
    )

    plt.ylabel("Validation score")
    plt.xlabel("Model")
    plt.title("Best MLP vs Best Perceptron")
    plt.ylim(0, 1)
    plt.legend(loc="lower right")
    plt.tight_layout()

    plt.savefig(
        os.path.join(output_dir, "mlp_vs_perceptron.png"),
        dpi=300
    )
    plt.close()

    # Figure 5: Validation confusion matrices
    best_perceptron_name = perceptron_results["best_model_name"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    ConfusionMatrixDisplay.from_predictions(
        data["y_val"],
        mlp_results["predictions"][best_mlp_name],
        labels=[0, 1],
        display_labels=["No Purchase", "Purchase"],
        cmap="Blues",
        colorbar=False,
        ax=axes[0]
    )

    axes[0].set_title("Best MLP")

    ConfusionMatrixDisplay.from_predictions(
        data["y_val"],
        perceptron_results["predictions"][best_perceptron_name],
        labels=[0, 1],
        display_labels=["No Purchase", "Purchase"],
        cmap="Oranges",
        colorbar=False,
        ax=axes[1]
    )

    axes[1].set_title("Best Perceptron")

    fig.suptitle("Validation Confusion Matrices")
    fig.tight_layout()

    fig.savefig(
        os.path.join(output_dir, "neural_models_confusion_matrices.png"),
        dpi=300
    )
    plt.close(fig)

    print(f"\nResults and figures saved to '{output_dir}/'.")

    return comparison

def save_models(mlp_results, perceptron_results, data,
                random_state=RANDOM_STATE, output_dir="models"):
    """Save the best trained models and preprocessing information."""

    os.makedirs(output_dir, exist_ok=True)

    # Retrieve the best models
    best_mlp = mlp_results["best_model"]
    best_perceptron = perceptron_results["best_model"]

    # Define file paths
    mlp_path = os.path.join(output_dir, "best_mlp.keras")
    perceptron_path = os.path.join(
        output_dir, "best_perceptron.joblib"
    )

    # Save the trained models
    best_mlp.save(mlp_path)
    joblib.dump(best_perceptron, perceptron_path)

    # Save preprocessing information for consisten future evaluation
    joblib.dump(
        {
            "scaler": data["scaler"],
            "feature_names": data["feature_names"],
            "random_state": random_state,
            "mlp_threshold": 0.5,
            "mlp_name": mlp_results["best_model_name"],
            "perceptron_name": perceptron_results["best_model_name"]
        },
        os.path.join(output_dir, "neural_preprocessing.joblib")
    )

    print("\n" + "=" * 60)
    print("SAVED NEURAL MODELS")

    # Reload both models to verify that saving was successful
    loaded_mlp = keras.models.load_model(
        mlp_path, compile=False
    )
    loaded_perceptron = joblib.load(perceptron_path)

    # Confirm that the saved models reproduce validation predictions
    mlp_predictions = (
        loaded_mlp.predict(data["X_val"], verbose=0).ravel() >= 0.5
    ).astype(int)

    perceptron_predictions = loaded_perceptron.predict(
        data["X_val"]
    )

    np.testing.assert_array_equal(
        mlp_predictions,
        mlp_results["predictions"][mlp_results["best_model_name"]]
    )

    np.testing.assert_array_equal(
        perceptron_predictions,
        perceptron_results["predictions"][
            perceptron_results["best_model_name"]
        ]
    )

    print("Model saving and loading verified successfully.")
    

def run_neural_models(
    filepath="data/online_shoppers_intention.csv",
    random_state=RANDOM_STATE,
    data=None
):
    """Run both neural model families and export their results."""

    # Prepare the dataset once for both model families
    if data is None:
        data = prepare_data(filepath, random_state)

    mlp_results = train_neural_network(
        filepath=filepath,
        random_state=random_state,
        data=data
    )

    perceptron_results = train_perceptron(
        filepath=filepath,
        random_state=random_state,
        data=data
    )

    comparison = export_results(
        mlp_results,
        perceptron_results,
        data
    )

    # Save the winning trained models
    save_models(
        mlp_results,
        perceptron_results,
        data,
        random_state=random_state
    )

    return {
        "mlp": mlp_results,
        "perceptron": perceptron_results,
        "comparison": comparison
    }

if __name__ == "__main__":
    run_neural_models()