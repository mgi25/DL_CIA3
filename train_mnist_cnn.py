# train_mnist_cnn.py
#
# Train a simple CNN on MNIST and save it as mnist_cnn.h5

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist

def main():
    # 1. Load MNIST data
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    print("Train images:", x_train.shape)
    print("Test images:", x_test.shape)

    # 2. Normalize to [0,1]
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # 3. Add channel dimension: (28, 28) -> (28, 28, 1)
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    num_classes = 10

    # 4. Build a small CNN
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),          # grayscale image
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax")
    ])

    model.summary()

    # 5. Compile
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # 6. Train
    history = model.fit(
        x_train, y_train,
        epochs=5,            # can increase to 10 if you want
        batch_size=64,
        validation_split=0.1,
        verbose=1
    )

    # 7. Evaluate
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTest accuracy: {test_acc:.4f}")
    print(f"Test loss: {test_loss:.4f}")

    # 8. Save model
    model.save("mnist_cnn.h5")
    print("\nModel saved as mnist_cnn.h5")

if __name__ == "__main__":
    main()
