"""
Train a CNN on:
- MNIST digits (0-9)
- EMNIST letters (A-Z, merged upper+lower)

Final classes: 36  (0-9, A-Z)
Model is saved as: emnist_mixed_cnn.h5
"""

import tensorflow as tf
import tensorflow_datasets as tfds

BATCH_SIZE = 128
EPOCHS = 10
NUM_CLASSES = 36   # 10 digits + 26 letters


# ---------- Preprocessing ----------

def preprocess_mnist(image, label):
    """MNIST: digits 0-9 -> labels 0-9"""
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.expand_dims(image, -1)     # (28,28,1)
    return image, label                   # labels stay 0-9


def preprocess_emnist_letters(image, label):
    """
    EMNIST/letters: labels are 1-26 (A-Z).
    We remap them to 10-35 so that:
    10->A, 11->B, ..., 35->Z
    """
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.expand_dims(image, -1)     # (28,28,1)
    label = label + 9                     # 1-26 -> 10-35
    return image, label


def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),

        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def main():
    print("Loading MNIST and EMNIST/letters from tensorflow_datasets...")
    mnist_train = tfds.load("mnist", split="train", as_supervised=True)
    mnist_test  = tfds.load("mnist", split="test",  as_supervised=True)

    emnist_train = tfds.load("emnist/letters", split="train", as_supervised=True)
    emnist_test  = tfds.load("emnist/letters", split="test",  as_supervised=True)

    # Apply preprocessing and combine
    train_ds = (
        mnist_train.map(preprocess_mnist)
        .concatenate(emnist_train.map(preprocess_emnist_letters))
        .shuffle(20000)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    test_ds = (
        mnist_test.map(preprocess_mnist)
        .concatenate(emnist_test.map(preprocess_emnist_letters))
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    model = build_model()
    model.summary()

    print("\nTraining...")
    history = model.fit(
        train_ds,
        epochs=EPOCHS,
        validation_data=test_ds
    )

    print("\nEvaluating on combined test set...")
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"Test accuracy: {test_acc:.4f}, loss: {test_loss:.4f}")

    model.save("emnist_mixed_cnn.h5")
    print("\nModel saved as emnist_mixed_cnn.h5")


if __name__ == "__main__":
    main()
