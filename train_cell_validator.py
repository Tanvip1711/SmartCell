
import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

DATASET_DIR = ROOT / "datasets" / "cell_validator"

CELL_DIR = DATASET_DIR / "cell"
NON_CELL_DIR = DATASET_DIR / "non_cell"

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "cell_image_validator.keras"
CONFIG_PATH = MODEL_DIR / "cell_image_validator_config.json"

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 15
SEED = 42

# Label 0 = NON_CELL
# Label 1 = CELL

VALID_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
}

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# COLLECT DATASET
# ============================================================

def collect_images(folder, label):

    if not folder.exists():
        raise FileNotFoundError(
            f"Dataset folder does not exist: {folder}"
        )

    files = [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    ]

    return [(str(p), label) for p in files]


def split_class(items):

    items = list(items)
    random.shuffle(items)

    total = len(items)

    if total < 10:
        raise ValueError(
            "Each class must contain at least 10 images. "
            f"Found only {total}."
        )

    train_end = int(total * 0.70)
    val_end = int(total * 0.85)

    train_items = items[:train_end]
    val_items = items[train_end:val_end]
    test_items = items[val_end:]

    if not train_items or not val_items or not test_items:
        raise ValueError(
            "Not enough images to create train, validation and test sets."
        )

    return train_items, val_items, test_items


# ============================================================
# LOAD AND SPLIT DATA
# ============================================================

def prepare_data():

    cell_items = collect_images(CELL_DIR, 1)
    non_cell_items = collect_images(NON_CELL_DIR, 0)

    print("\nDataset counts")
    print("---------------------------")
    print("CELL:", len(cell_items))
    print("NON_CELL:", len(non_cell_items))

    if len(cell_items) < 10 or len(non_cell_items) < 10:
        raise ValueError(
            "Please provide at least 10 images in each class. "
            "More diverse images are strongly recommended."
        )

    cell_train, cell_val, cell_test = split_class(cell_items)

    non_train, non_val, non_test = split_class(non_cell_items)

    train_items = cell_train + non_train
    val_items = cell_val + non_val
    test_items = cell_test + non_test

    random.shuffle(train_items)
    random.shuffle(val_items)
    random.shuffle(test_items)

    print("\nSplit counts")
    print("---------------------------")
    print("Training:", len(train_items))
    print("Validation:", len(val_items))
    print("Testing:", len(test_items))

    return train_items, val_items, test_items


# ============================================================
# IMAGE DECODING
# ============================================================

def load_image(path, label):

    image_bytes = tf.io.read_file(path)

    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        [IMAGE_SIZE, IMAGE_SIZE]
    )

    image = tf.cast(image, tf.float32)

    label = tf.cast(label, tf.float32)

    return image, label


def make_dataset(items, training=False):

    paths = [item[0] for item in items]
    labels = [item[1] for item in items]

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(items),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


# ============================================================
# BUILD MODEL
# ============================================================

def build_model():

    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.10),
        layers.RandomZoom(0.10),
        layers.RandomContrast(0.10),
    ], name="image_augmentation")

    base_model = MobileNetV2(
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    # First train the new classification head.
    base_model.trainable = False

    inputs = layers.Input(
        shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
    )

    x = augmentation(inputs)

    # MobileNetV2 expects values in [-1, 1].
    x = layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1
    )(x)

    x = base_model(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.30)(x)

    x = layers.Dense(
        128,
        activation="relu"
    )(x)

    x = layers.Dropout(0.25)(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="cell_probability"
    )(x)

    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall")
        ]
    )

    return model, base_model


# ============================================================
# PREDICT DATASET PROBABILITIES
# ============================================================

def get_predictions(model, dataset):

    probabilities = []
    labels = []

    for images, batch_labels in dataset:

        preds = model.predict(
            images,
            verbose=0
        ).reshape(-1)

        probabilities.extend(preds.tolist())
        labels.extend(batch_labels.numpy().tolist())

    return np.asarray(probabilities), np.asarray(labels).astype(int)


# ============================================================
# CHOOSE A CONSERVATIVE THRESHOLD
# ============================================================

def choose_threshold(model, validation_dataset):

    probabilities, labels = get_predictions(
        model,
        validation_dataset
    )

    non_cell_probs = probabilities[labels == 0]

    if len(non_cell_probs) == 0:
        raise ValueError(
            "Validation set does not contain NON_CELL images."
        )

    # Select a threshold above almost all validation NON_CELL scores.
    # A high threshold is deliberately used to reduce false acceptance.
    threshold = float(
        np.quantile(non_cell_probs, 0.99)
    )

    threshold = max(0.90, threshold)

    # Sigmoid scores are below 1.0; keep the threshold usable.
    threshold = min(threshold, 0.999)

    print("\nSelected CELL acceptance threshold:", threshold)

    return threshold


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(model, test_dataset, threshold):

    probabilities, labels = get_predictions(
        model,
        test_dataset
    )

    predicted = (
        probabilities >= threshold
    ).astype(int)

    true_cell = labels == 1
    true_non_cell = labels == 0

    correct = int(np.sum(predicted == labels))

    accuracy = correct / max(len(labels), 1)

    false_accepts = int(
        np.sum(predicted[true_non_cell] == 1)
    )

    non_cell_total = int(np.sum(true_non_cell))

    false_rejection = int(
        np.sum(predicted[true_cell] == 0)
    )

    cell_total = int(np.sum(true_cell))

    false_accept_rate = (
        false_accepts / non_cell_total
        if non_cell_total else 0.0
    )

    false_rejection_rate = (
        false_rejection / cell_total
        if cell_total else 0.0
    )

    print("\nHELD-OUT TEST RESULTS")
    print("--------------------------------")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Non-cell false acceptance: {false_accept_rate * 100:.2f}%")
    print(f"Cell false rejection: {false_rejection_rate * 100:.2f}%")
    print("False non-cell accepts:", false_accepts)
    print("False cell rejects:", false_rejection)

    return {
        "test_accuracy": float(accuracy),
        "non_cell_false_accept_rate": float(false_accept_rate),
        "cell_false_rejection_rate": float(false_rejection_rate),
        "test_images": int(len(labels))
    }


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    print("SMARTCELL CELL IMAGE VALIDATOR TRAINING")
    print("TensorFlow:", tf.__version__)

    train_items, val_items, test_items = prepare_data()

    train_ds = make_dataset(
        train_items,
        training=True
    )

    val_ds = make_dataset(val_items)

    test_ds = make_dataset(test_items)

    model, base_model = build_model()

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=0.00001
        )
    ]

    print("\nStarting model training...")

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    # Optional fine-tuning of the last MobileNetV2 layers.
    print("\nFine-tuning the last MobileNetV2 layers...")

    base_model.trainable = True

    for layer in base_model.layers[:-30]:
        layer.trainable = False

    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.00001
        ),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall")
        ]
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=5,
        callbacks=callbacks
    )

    # Select threshold using validation data only.
    threshold = choose_threshold(
        model,
        val_ds
    )

    # Test set is kept separate from training and threshold selection.
    metrics = evaluate_model(
        model,
        test_ds,
        threshold
    )

    model.save(MODEL_PATH)

    config = {
        "image_size": IMAGE_SIZE,
        "threshold": threshold,
        "class_mapping": {
            "0": "NON_CELL",
            "1": "CELL"
        },
        "metrics": metrics,
        "model_name": "MobileNetV2",
        "description": (
            "Binary classifier for blood-cell microscopy image "
            "validation. It is a research screening filter, not "
            "a guarantee of image authenticity."
        )
    }

    CONFIG_PATH.write_text(
        json.dumps(config, indent=4),
        encoding="utf-8"
    )

    print("\nTRAINING COMPLETED")
    print("--------------------------------")
    print("Model saved:", MODEL_PATH)
    print("Configuration saved:", CONFIG_PATH)
    print("CELL threshold:", threshold)


if __name__ == "__main__":
    main()
