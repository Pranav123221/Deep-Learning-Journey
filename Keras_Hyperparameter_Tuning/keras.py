
"""
===============================================================
PROJECT: Automated Hyperparameter Optimization using KerasTuner
FRAMEWORK: TensorFlow / Keras
DATASET: Fashion-MNIST
OPTIMIZERS:
    1. Random Search
    2. Bayesian Optimization
    3. Hyperband

FEATURES:
    - Data preprocessing
    - CNN architecture search
    - Dynamic hyperparameter configuration
    - Automated model tuning
    - Early stopping
    - Learning rate scheduling
    - Best hyperparameter extraction
    - Model evaluation
    - Comparative analysis
    - Model persistence
    - Training history visualization
    - Confusion matrix
===============================================================
"""

import os
import json
import random
import numpy as np
import tensorflow as tf
import keras_tuner as kt
import matplotlib.pyplot as plt

from datetime import datetime
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    TensorBoard
)


# =============================================================
# 1. CONFIGURATION
# =============================================================

SEED = 42

BATCH_SIZE = 128
EPOCHS = 20

MAX_TRIALS = 15
HYPERBAND_FACTOR = 3

NUM_CLASSES = 10
IMAGE_SHAPE = (28, 28, 1)

OUTPUT_DIR = "results"
MODEL_DIR = "saved_models"
LOG_DIR = "logs"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("=" * 65)
print("KERASTUNER AUTOMATED HYPERPARAMETER OPTIMIZATION")
print("=" * 65)


# =============================================================
# 2. DATASET LOADING
# =============================================================

def load_dataset():

    print("\nLoading Fashion-MNIST dataset...")

    (x_train, y_train), (x_test, y_test) = (
        tf.keras.datasets.fashion_mnist.load_data()
    )

    # Normalize pixel values
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Reshape images for CNN
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    # Create validation split
    x_val = x_train[-10000:]
    y_val = y_train[-10000:]

    x_train = x_train[:-10000]
    y_train = y_train[:-10000]

    print("Training samples:", len(x_train))
    print("Validation samples:", len(x_val))
    print("Testing samples:", len(x_test))

    return (
        (x_train, y_train),
        (x_val, y_val),
        (x_test, y_test)
    )


# =============================================================
# 3. DATA VISUALIZATION
# =============================================================

def visualize_dataset(x_train, y_train):

    class_names = [
        "T-shirt/top",
        "Trouser",
        "Pullover",
        "Dress",
        "Coat",
        "Sandal",
        "Shirt",
        "Sneaker",
        "Bag",
        "Ankle boot"
    ]

    plt.figure(figsize=(12, 6))

    for i in range(15):

        plt.subplot(3, 5, i + 1)

        plt.imshow(x_train[i].squeeze(), cmap="gray")

        plt.title(class_names[y_train[i]])

        plt.axis("off")

    plt.tight_layout()
    plt.savefig("dataset_visualization.png")
    plt.show()


# =============================================================
# 4. HYPERPARAMETER SEARCH SPACE
# =============================================================

def build_model(hp):

    model = models.Sequential()

    model.add(
        layers.Input(shape=IMAGE_SHAPE)
    )

    # Tunable number of convolutional blocks
    conv_blocks = hp.Int(
        "conv_blocks",
        min_value=1,
        max_value=3,
        step=1
    )

    for block in range(conv_blocks):

        filters = hp.Int(
            f"filters_{block}",
            min_value=32,
            max_value=128,
            step=32
        )

        kernel_size = hp.Choice(
            f"kernel_size_{block}",
            values=[3, 5]
        )

        model.add(
            layers.Conv2D(
                filters=filters,
                kernel_size=kernel_size,
                padding="same",
                activation="relu"
            )
        )

        model.add(layers.BatchNormalization())

        model.add(layers.MaxPooling2D(pool_size=2))

    # Flatten feature maps
    model.add(layers.Flatten())

    # Tunable dense layer
    dense_units = hp.Int(
        "dense_units",
        min_value=64,
        max_value=512,
        step=64
    )

    model.add(
        layers.Dense(
            units=dense_units,
            activation="relu"
        )
    )

    # Tunable dropout
    dropout_rate = hp.Float(
        "dropout_rate",
        min_value=0.2,
        max_value=0.6,
        step=0.1
    )

    model.add(
        layers.Dropout(dropout_rate)
    )

    # Output layer
    model.add(
        layers.Dense(
            NUM_CLASSES,
            activation="softmax"
        )
    )

    # Tunable learning rate
    learning_rate = hp.Float(
        "learning_rate",
        min_value=1e-4,
        max_value=1e-2,
        sampling="log"
    )

    optimizer_name = hp.Choice(
        "optimizer",
        values=["adam", "rmsprop"]
    )

    if optimizer_name == "adam":

        optimizer = tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        )

    else:

        optimizer = tf.keras.optimizers.RMSprop(
            learning_rate=learning_rate
        )

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# =============================================================
# 5. CALLBACK CONFIGURATION
# =============================================================

def get_callbacks(name):

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
        verbose=1
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )

    tensorboard = TensorBoard(
        log_dir=os.path.join(LOG_DIR, name),
        histogram_freq=0
    )

    return [
        early_stopping,
        reduce_lr,
        tensorboard
    ]


# =============================================================
# 6. RANDOM SEARCH
# =============================================================

def run_random_search(train_data, val_data):

    print("\n" + "=" * 65)
    print("STARTING RANDOM SEARCH")
    print("=" * 65)

    x_train, y_train = train_data
    x_val, y_val = val_data

    tuner = kt.RandomSearch(
        hypermodel=build_model,

        objective="val_accuracy",

        max_trials=MAX_TRIALS,

        executions_per_trial=1,

        directory=OUTPUT_DIR,

        project_name="random_search",

        seed=SEED,

        overwrite=True
    )

    tuner.search_space_summary()

    tuner.search(
        x_train,
        y_train,

        validation_data=(x_val, y_val),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        callbacks=get_callbacks("random_search"),

        verbose=1
    )

    tuner.results_summary()

    best_hp = tuner.get_best_hyperparameters(
        num_trials=1
    )[0]

    return tuner, best_hp


# =============================================================
# 7. BAYESIAN OPTIMIZATION
# =============================================================

def run_bayesian_optimization(train_data, val_data):

    print("\n" + "=" * 65)
    print("STARTING BAYESIAN OPTIMIZATION")
    print("=" * 65)

    x_train, y_train = train_data
    x_val, y_val = val_data

    tuner = kt.BayesianOptimization(
        hypermodel=build_model,

        objective="val_accuracy",

        max_trials=MAX_TRIALS,

        num_initial_points=5,

        executions_per_trial=1,

        directory=OUTPUT_DIR,

        project_name="bayesian_optimization",

        seed=SEED,

        overwrite=True
    )

    tuner.search_space_summary()

    tuner.search(
        x_train,
        y_train,

        validation_data=(x_val, y_val),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        callbacks=get_callbacks("bayesian_optimization"),

        verbose=1
    )

    tuner.results_summary()

    best_hp = tuner.get_best_hyperparameters(
        num_trials=1
    )[0]

    return tuner, best_hp


# =============================================================
# 8. HYPERBAND OPTIMIZATION
# =============================================================

def run_hyperband(train_data, val_data):

    print("\n" + "=" * 65)
    print("STARTING HYPERBAND OPTIMIZATION")
    print("=" * 65)

    x_train, y_train = train_data
    x_val, y_val = val_data

    tuner = kt.Hyperband(
        hypermodel=build_model,

        objective="val_accuracy",

        max_epochs=EPOCHS,

        factor=HYPERBAND_FACTOR,

        hyperband_iterations=1,

        executions_per_trial=1,

        directory=OUTPUT_DIR,

        project_name="hyperband",

        seed=SEED,

        overwrite=True
    )

    tuner.search_space_summary()

    tuner.search(
        x_train,
        y_train,

        validation_data=(x_val, y_val),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        callbacks=get_callbacks("hyperband"),

        verbose=1
    )

    tuner.results_summary()

    best_hp = tuner.get_best_hyperparameters(
        num_trials=1
    )[0]

    return tuner, best_hp


# =============================================================
# 9. EXTRACT BEST HYPERPARAMETERS
# =============================================================

def display_best_parameters(name, best_hp):

    print("\n" + "=" * 65)
    print(f"BEST HYPERPARAMETERS: {name}")
    print("=" * 65)

    parameters = best_hp.values

    for key, value in parameters.items():

        print(f"{key}: {value}")

    return parameters


# =============================================================
# 10. SAVE HYPERPARAMETERS
# =============================================================

def save_hyperparameters(results):

    output_file = os.path.join(
        OUTPUT_DIR,
        "best_hyperparameters.json"
    )

    with open(output_file, "w") as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\nHyperparameters saved:", output_file)


# =============================================================
# 11. TRAIN BEST MODEL
# =============================================================

def train_best_model(
    tuner,
    name,
    train_data,
    val_data
):

    print("\nTraining best model:", name)

    x_train, y_train = train_data
    x_val, y_val = val_data

    model = tuner.get_best_models(
        num_models=1
    )[0]

    history = model.fit(
        x_train,
        y_train,

        validation_data=(x_val, y_val),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        callbacks=get_callbacks(name + "_final"),

        verbose=1
    )

    model_path = os.path.join(
        MODEL_DIR,
        name + ".keras"
    )

    model.save(model_path)

    print("Model saved:", model_path)

    return model, history


# =============================================================
# 12. MODEL EVALUATION
# =============================================================

def evaluate_model(model, x_test, y_test, name):

    print("\n" + "=" * 65)
    print("MODEL EVALUATION:", name)
    print("=" * 65)

    loss, accuracy = model.evaluate(
        x_test,
        y_test,
        verbose=1
    )

    predictions = model.predict(
        x_test,
        verbose=1
    )

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    print("\nTest Loss:", loss)
    print("Test Accuracy:", accuracy)

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predicted_classes
        )
    )

    cm = confusion_matrix(
        y_test,
        predicted_classes
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm
    )

    display.plot(
        cmap="Blues",
        xticks_rotation=45
    )

    plt.title(f"Confusion Matrix - {name}")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            name + "_confusion_matrix.png"
        )
    )

    plt.show()

    return {
        "test_loss": float(loss),
        "test_accuracy": float(accuracy)
    }


# =============================================================
# 13. TRAINING HISTORY VISUALIZATION
# =============================================================

def plot_history(history, name):

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)

    plt.plot(
        history.history["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        history.history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.title(f"Accuracy - {name}")

    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")

    plt.legend()

    plt.subplot(1, 2, 2)

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.title(f"Loss - {name}")

    plt.xlabel("Epochs")
    plt.ylabel("Loss")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            name + "_training_history.png"
        )
    )

    plt.show()


# =============================================================
# 14. COMPARE OPTIMIZATION METHODS
# =============================================================

def compare_results(results):

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)

    for name, metrics in results.items():

        print(f"\n{name}")

        print(
            "Test Accuracy:",
            f"{metrics['test_accuracy']:.4f}"
        )

        print(
            "Test Loss:",
            f"{metrics['test_loss']:.4f}"
        )

    names = list(results.keys())

    accuracies = [
        results[name]["test_accuracy"]
        for name in names
    ]

    plt.figure(figsize=(10, 6))

    plt.bar(names, accuracies)

    plt.title("KerasTuner Strategy Comparison")

    plt.xlabel("Optimization Strategy")
    plt.ylabel("Test Accuracy")

    plt.ylim(0, 1)

    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "strategy_comparison.png"
        )
    )

    plt.show()

    best_strategy = max(
        results,
        key=lambda name: results[name]["test_accuracy"]
    )

    print("\nBest strategy based on test accuracy:")

    print(best_strategy)


# =============================================================
# 15. MAIN EXECUTION PIPELINE
# =============================================================

def main():

    start_time = datetime.now()

    # Load dataset
    train_data, val_data, test_data = load_dataset()

    x_train, y_train = train_data

    x_test, y_test = test_data

    visualize_dataset(x_train, y_train)

    # Run all optimization strategies
    random_tuner, random_hp = run_random_search(
        train_data,
        val_data
    )

    bayesian_tuner, bayesian_hp = run_bayesian_optimization(
        train_data,
        val_data
    )

    hyperband_tuner, hyperband_hp = run_hyperband(
        train_data,
        val_data
    )

    # Save best hyperparameters
    best_parameters = {

        "random_search": display_best_parameters(
            "Random Search",
            random_hp
        ),

        "bayesian_optimization": display_best_parameters(
            "Bayesian Optimization",
            bayesian_hp
        ),

        "hyperband": display_best_parameters(
            "Hyperband",
            hyperband_hp
        )
    }

    save_hyperparameters(best_parameters)

    # Train best models and evaluate
    tuners = {

        "random_search": random_tuner,

        "bayesian_optimization": bayesian_tuner,

        "hyperband": hyperband_tuner
    }

    evaluation_results = {}

    for name, tuner in tuners.items():

        model, history = train_best_model(
            tuner,
            name,
            train_data,
            val_data
        )

        metrics = evaluate_model(
            model,
            x_test,
            y_test,
            name
        )

        evaluation_results[name] = metrics

        plot_history(
            history,
            name
        )

    # Final comparison
    compare_results(evaluation_results)

    # Save final evaluation
    with open(
        os.path.join(OUTPUT_DIR, "evaluation_results.json"),
        "w"
    ) as file:

        json.dump(
            evaluation_results,
            file,
            indent=4
        )

    end_time = datetime.now()

    print("\n" + "=" * 65)

    print("EXPERIMENT COMPLETED SUCCESSFULLY")

    print("Start:", start_time)

    print("End:", end_time)

    print("Total Duration:", end_time - start_time)

    print("=" * 65)


if __name__ == "__main__":

    main()
