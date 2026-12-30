import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from step2_preprocessing import prepare_data, evaluate_model, RANDOM_STATE


def build_mlp(input_dim):
    """Build and compile a multilayer perceptron
    with dropout regularisation."""

    model = keras.Sequential([
        keras.Input(shape=(input_dim,)),

        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),

        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),

        layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


def train_neural_network(
    filepath="data/online_shoppers_intention.csv",
    random_state=RANDOM_STATE,
    data=None
):
    """Train and evaluate the initial neural network with early stopping
    and balanced class weights."""

    # Set the random seed for reproducibility
    tf.keras.utils.set_random_seed(random_state)

    # Load the group's preprocessed dataset
    if data is None:
        data = prepare_data(filepath, random_state)

    X_train = data["X_train"]
    X_val = data["X_val"]
    y_train = data["y_train"]
    y_val = data["y_val"]

    # Calculate balanced class weights using only the training labels
    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    class_weights = dict(zip(classes, weights))

    print("Class weights: ", class_weights)

    # Build the model using the number of encoded features
    model = build_mlp(X_train.shape[1])

    model.summary()

    # Stop training when validation loss stops improving
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        min_delta=0.001,
        patience=5,
        restore_best_weights=True,
        verbose=1
)

    # Train the neural network with early stopping
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=32,
        verbose=1,
        callbacks=[early_stopping],
        class_weight=class_weights
    )

    # Generate validation predictions
    y_prob = model.predict(X_val, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    # Evaluate using the group's shared evaluation function
    results = evaluate_model(
        "MLP (Early Stopping + Class Weighting + Dropout)",
        y_val,
        y_pred,
        y_prob
    )

    return {
        "model": model,
        "history": history,
        "results": results
    }


if __name__ == "__main__":
    train_neural_network()
