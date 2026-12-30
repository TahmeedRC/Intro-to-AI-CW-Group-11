import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.utils.class_weight import compute_class_weight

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


if __name__ == "__main__":
    train_neural_network()